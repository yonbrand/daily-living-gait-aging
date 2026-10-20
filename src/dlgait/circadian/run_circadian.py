"""Circadian pipeline: raw accelerometry -> MIMS -> rest-activity rhythm metrics.

Deliberately SEPARATE from extraction/run_pipeline.py rather than a stage inside it.
That pipeline resamples every recording to 30 Hz because ElderNet and the gait bout
detector want it, but MIMS is defined as an interpolation to 100 Hz from the NATIVE
signal, so routing native -> 30 -> 100 is a lossy detour that serves nothing here.
The MIMS port was validated against CDC's official PAXMTSM on the native path
(Pearson 1.000, 0.3% median error, 544,595 minutes), so building on it means shipping
the path that was actually tested. Keeping the two apart also means circadian work
cannot perturb gait and neither has to compromise for the other.

Chain, per recording:

  decode (io_utils, any of .mat / .cwa(.gz) / .bin(.gz))
    -> actipy gravity calibration, with CalibOK recorded rather than discarded
    -> actipy non-wear detection at the project's tuned thresholds
    -> MIMS at native sampling rate (extraction/mims_python.py)
    -> minute MIMS, non-wear minutes set NaN
    -> valid-day filter, then RAR metrics (circadian/rar_metrics.py)

Faithful to Wallace DA et al., Sleep 2023;46(11):zsad220 on the choices that matter:
MIMS as the activity measure, a valid day is >= 16 h of wear, a participant needs
>= 4 valid days, IS/IV on hourly means and L5/M10/RA minute-wise (nparACT's split).

One deliberate departure: Wallace multiply-imputes missing minutes with
`accelmissing`; we exclude them. Imputation injects synthetic minute-to-minute
variation straight into IV's numerator, and we would rather drop an under-covered day
than manufacture rhythm. Recorded per recording so the cost is visible.

No resampling, no gap imputation, no ENMO anywhere in this file.

Point --raw-root at the folder of raw recordings. Resumable: one CSV row per
recording, appended as it completes, and a re-run
skips whatever is already present.

Outputs: <out-dir>/circadian_rar.csv, <out-dir>/circadian_failures.csv
"""
from __future__ import annotations

import argparse
import os
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

VALID_DAY_WEAR_MIN = 16 * 60     # Wallace: a valid day is >= 16 h of wear
MIN_VALID_DAYS = 4               # Wallace: exclude participants with < 4 valid days
NONWEAR_PATIENCE = "120m"        # project-tuned; actipy's 90m is too aggressive for
NONWEAR_STDTOL = 0.013           # elderly subjects with quiet sleep

# EVERY row is written with EXACTLY these columns, in this order. pandas'
# to_csv(mode="a") writes whatever columns the row happens to carry, ignoring the
# header already on disk, so a short early-exit row (say "only 2 valid days", which
# has no rar_* keys) completing first would fix a truncated header and silently
# misalign every subsequent row's values against it. Rows are reindexed onto this
# schema before writing so that cannot happen.
ROW_FIELDS = [
    "file", "sub_id", "canonical_id", "device", "fs_native", "status",
    "CalibOK", "CalibErrorBefore_mg", "CalibErrorAfter_mg", "NonwearDays",
    "wear_frac_sample", "n_wear_segments", "n_days_recorded", "n_valid_days",
    "n_minutes", "n_hours_observed", "n_days_spanned",
    "rar_is", "rar_iv", "rar_l5", "rar_m10", "rar_ra", "rar_l5_onset_hour",
    "mims_median",
]


def _append_row(row, path):
    """Append one row on the fixed ROW_FIELDS schema."""
    pd.DataFrame([row]).reindex(columns=ROW_FIELDS).to_csv(
        path, mode="a", index=False, header=not os.path.exists(path))


def _device_of(path):
    p = str(path).lower()
    if p.endswith(".cwa") or p.endswith(".cwa.gz"):
        return "Axivity"
    if p.endswith(".bin") or p.endswith(".bin.gz"):
        return "GENEActive"
    return "Axivity" if "axivity" in p else "GENEActive"


def process_one(file_path):
    """Full chain for one recording. Returns a dict row, or raises."""
    import actipy.processing as P
    from dlgait.extraction.io_utils import extract_raw_data, parse_subject_id, canonical_id
    from dlgait.extraction.mims_python import compute_mims
    from dlgait.circadian.rar_metrics import compute_rar

    sub_id = parse_subject_id(str(file_path))
    row = {"file": os.path.basename(str(file_path)), "sub_id": sub_id,
           "canonical_id": canonical_id(sub_id) if sub_id else None,
           "device": _device_of(file_path)}
    if sub_id is None:
        raise ValueError("filename does not match any known device convention")

    d = extract_raw_data(str(file_path), row["device"])
    if d is None:
        raise ValueError("extract_raw_data returned None")
    fs = float(d["fs"])
    row["fs_native"] = fs

    # Build the frame with the project's own helper rather than by hand: actipy's
    # calibrate_gravity memory-maps the columns and rejects a float32 frame with
    # "First element of field tuple is neither a tuple nor str".
    from dlgait.extraction.preprocessing import _acc_to_df
    df = _acc_to_df(d["acc"], fs, d["start_time_str"])
    del d

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df, ci = P.calibrate_gravity(df)
        # Non-wear is flagged, never imputed: actipy writes NaN, which propagates to
        # NaN minutes below and is excluded from every metric.
        df, ni = P.flag_nonwear(df, patience=NONWEAR_PATIENCE, stdtol=NONWEAR_STDTOL)
    row["CalibOK"] = int(ci.get("CalibOK", 0))
    row["CalibErrorBefore_mg"] = ci.get("CalibErrorBefore(mg)", np.nan)
    row["CalibErrorAfter_mg"] = ci.get("CalibErrorAfter(mg)", np.nan)
    row["NonwearDays"] = ni.get("NonwearTime(days)", np.nan)

    xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    t_sec = df.index[0].value / 1e9 + np.arange(len(df)) / fs
    wear_sample = np.isfinite(xyz).all(axis=1)
    del df
    row["wear_frac_sample"] = float(wear_sample.mean())

    # MIMS is computed PER CONTIGUOUS WEAR SEGMENT, never over the whole recording.
    # flag_nonwear writes NaN, and compute_mims drops non-finite samples before
    # splining, so a single pass would interpolate straight across a multi-hour
    # non-wear gap and then run the causal IIR filter through that fabricated
    # stretch, contaminating real minutes on the far side (council). Segmenting
    # first means a gap simply produces no minutes.
    edges = np.flatnonzero(np.diff(wear_sample.astype(np.int8)) != 0) + 1
    min_seg = int(4 * 3600 * fs)          # a segment shorter than 4 h cannot carry
    pieces = []                            # an hourly rhythm estimate anyway
    for seg in np.split(np.arange(len(wear_sample)), edges):
        if not wear_sample[seg[0]] or len(seg) < min_seg:
            continue
        v, g0 = compute_mims(xyz[seg], fs, epoch_sec=60.0, t_sec=t_sec[seg])
        pieces.append(pd.Series(
            v, index=pd.date_range(pd.to_datetime(g0, unit="s"),
                                   periods=len(v), freq="1min")))
    del xyz
    row["n_wear_segments"] = len(pieces)
    if not pieces:
        row["status"] = "no wear segment >= 4 h"
        return row
    mims = pd.concat(pieces).sort_index()
    mims = mims[~mims.index.duplicated()].replace(-0.01, np.nan)
    del pieces

    # Every epoch grid is floored to a whole minute of Unix time by compute_mims, so
    # the concatenated index must land exactly on minute boundaries. Asserted rather
    # than assumed: a sub-minute offset would silently NaN whole recordings.
    off = (mims.index.view("int64") // 10 ** 9) % 60
    if (off != 0).any():
        raise AssertionError(f"MIMS index not minute-aligned (offsets {set(off[:5])})")

    per_day = mims.notna().groupby(mims.index.normalize()).sum()
    valid_days = per_day[per_day >= VALID_DAY_WEAR_MIN].index
    row["n_valid_days"] = int(len(valid_days))
    row["n_days_recorded"] = int(len(per_day))
    if len(valid_days) < MIN_VALID_DAYS:
        row["status"] = f"only {len(valid_days)} valid days (<{MIN_VALID_DAYS})"
        return row

    mims = mims[mims.index.normalize().isin(valid_days)]
    row.update(compute_rar(mims))
    row["mims_median"] = float(np.nanmedian(mims.to_numpy()))
    row["status"] = "ok"
    return row


def _worker(fp):
    try:
        return process_one(fp), None
    except Exception as e:
        return ({"file": os.path.basename(str(fp)), "status": "FAILED"},
                f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8,
                    help="8 by default, not 12: a 10-day recording at 100 Hz needs "
                         "several GB while MIMS interpolates and filters it")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patterns", nargs="*",
                    default=["*.cwa.gz", "*.cwa", "*.bin.gz", "*.bin", "*.mat"])
    args = ap.parse_args()

    from dlgait.extraction.io_utils import list_input_files
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "circadian_rar.csv")
    fail_csv = os.path.join(args.out_dir, "circadian_failures.csv")

    files = list_input_files(args.raw_root, patterns=args.patterns)
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv, usecols=["file"]).file)
    todo = [f for f in files if os.path.basename(str(f)) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[circadian] {len(files)} raw files, {len(done)} cached, "
          f"{len(todo)} to do, {args.workers} workers", flush=True)
    if not todo:
        return

    def note_failure(fname, err, i):
        _append_row({"file": fname, "status": "FAILED"}, out_csv)
        pd.DataFrame([{"file": fname, "error": err}]).to_csv(
            fail_csv, mode="a", index=False, header=not os.path.exists(fail_csv))
        print(f"[{i}/{len(todo)}] {fname}: FAILED {err.splitlines()[0]}", flush=True)

    n_ok = n_fail = 0
    # Submitted in chunks rather than all 2,695 at once. A worker killed by the OS
    # (a long high-rate recording can want several GB while MIMS interpolates and
    # filters it) breaks the whole pool: every outstanding future then raises
    # BrokenProcessPool and an entire overnight batch is lost. Chunking bounds the
    # blast radius to one chunk, and the CSV checkpoint means a re-run resumes.
    CHUNK = max(args.workers * 4, 16)
    done_n = 0
    for start in range(0, len(todo), CHUNK):
        batch = todo[start:start + CHUNK]
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_worker, f): f for f in batch}
                for fut in as_completed(futs):
                    done_n += 1
                    try:
                        row, err = fut.result()
                    except Exception as e:      # worker process died, not raised
                        note_failure(os.path.basename(str(futs[fut])),
                                     f"{type(e).__name__}: {e}", done_n)
                        n_fail += 1
                        continue
                    _append_row(row, out_csv)
                    if err:
                        n_fail += 1
                        pd.DataFrame([{"file": row["file"], "error": err}]).to_csv(
                            fail_csv, mode="a", index=False,
                            header=not os.path.exists(fail_csv))
                        print(f"[{done_n}/{len(todo)}] {row['file']}: FAILED "
                              f"{err.splitlines()[0]}", flush=True)
                    else:
                        n_ok += 1
                        st = row.get("status", "?")
                        extra = (f"IS={row.get('rar_is', float('nan')):.3f} "
                                 f"IV={row.get('rar_iv', float('nan')):.3f} "
                                 f"days={row.get('n_valid_days')}"
                                 ) if st == "ok" else st
                        print(f"[{done_n}/{len(todo)}] {row['file']}  {extra}",
                              flush=True)
        except Exception as e:
            print(f"[circadian] pool died on chunk {start//CHUNK}: "
                  f"{type(e).__name__}: {e}; continuing", flush=True)
    print(f"\n[circadian] done: {n_ok} processed, {n_fail} failed -> {out_csv}",
          flush=True)


if __name__ == "__main__":
    main()
