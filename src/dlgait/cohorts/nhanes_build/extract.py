"""Extract gait, daily activity and sleep features for the NHANES cohort, one
participant at a time, from the raw 80 Hz archives on ftp.cdc.gov.

    python -m dlgait.cohorts.nhanes_build.extract --cohort-csv <cohort_demographics.csv>
        --out-dir <features> --work-dir <scratch> [--shard i/n] [--weights-dir <dir>]

Per participant: download {SEQN}.tar.bz2 -> extract into <work-dir> -> read
(reader.read_nhanes_subject) -> dlgait.extraction.run_pipeline.process_raw_data ->
delete the raw files. Outputs per participant {SEQN}_0.csv in <out-dir>/{bouts,
windows,daily_pa,daily_sleep,rar}/, the input of `build`.

Resumable: a participant with every stage output, or with a failed sentinel
(<out-dir>/failed/, e.g. under 72 h of wear), is skipped. --shard i/n processes the
participants at positions i, i+n, i+2n, ... of the seqn-sorted cohort, so n workers
with distinct i cover the cohort once; each writes <out-dir>/_DONE_shard_i_of_n when
its share is finished. Give each worker its own --work-dir.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

import pandas as pd

from dlgait.cohorts.nhanes_build.download import fetch_raw
from dlgait.cohorts.nhanes_build.reader import read_nhanes_subject, safe_extract

logger = logging.getLogger("nhanes_extract")


def shard_rows(cohort: pd.DataFrame, i: int, n: int) -> pd.DataFrame:
    """Rows i, i+n, ... of the cohort sorted by seqn."""
    if not 0 <= i < n:
        raise ValueError(f"shard {i}/{n}: need 0 <= i < n")
    c = cohort.sort_values("seqn").reset_index(drop=True)
    return c.iloc[i::n]


def _parse_shard(s: str):
    i, n = (int(x) for x in s.split("/"))
    return i, n


def _cleanup(work: Path, seqn: int):
    for p in (work / str(seqn), work / f"{seqn}.tar.bz2", work / f"{seqn}.tar.bz2.part"):
        try:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        except OSError as e:
            logger.error(f"could not remove {p}: {e}")


def run(cohort_csv: Path, out_dir: Path, work_dir: Path, shard=(0, 1),
        weights_dir: Path | None = None, min_free_gb=15.0) -> int:
    """Process this shard's participants; returns how many remain unprocessed."""
    import torch

    from dlgait.config import load_paths
    from dlgait.extraction import run_pipeline as rp
    from dlgait.extraction.config import load_config

    out_dir, work = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    o, w = os.path.realpath(out_dir), os.path.realpath(work)
    if o == w or o.startswith(w + os.sep) or w.startswith(o + os.sep):
        raise SystemExit("--out-dir and --work-dir must be disjoint "
                         "(the work dir is emptied per participant)")

    cfg = load_config(None, weights_dir=weights_dir or load_paths().weights)
    rp.check_weights(cfg)
    stages = set(rp.ALL_STAGES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = rp.load_all_models(cfg, device)

    cohort = pd.read_csv(cohort_csv)[["seqn", "cycle"]].dropna()
    cohort["seqn"] = cohort["seqn"].astype(int)
    todo = shard_rows(cohort, *shard)

    def done(sid):
        return (rp._failed_sentinel(sid, out_dir).exists()
                or all(rp._stage_output_marker(s, sid, out_dir).exists() for s in stages))

    n_ok = n_fail = 0
    for row in todo.itertuples():
        seqn, cycle = int(row.seqn), str(row.cycle)
        sid = f"{seqn}_0"
        if done(sid):
            continue
        free_gb = min(shutil.disk_usage(out_dir).free, shutil.disk_usage(work).free) / 1e9
        if free_gb < min_free_gb:
            logger.error(f"stop: {free_gb:.1f} GB free < {min_free_gb}")
            break
        try:
            archive = fetch_raw(seqn, cycle, work)
            safe_extract(archive, work / str(seqn))
            raw = read_nhanes_subject(work / str(seqn))
            rp.process_raw_data(sid, raw, models, cfg, device, out_dir, stages)
            if all(rp._stage_output_marker(s, sid, out_dir).exists() for s in stages):
                n_ok += 1
                logger.info(f"{sid} ok")
            else:
                # e.g. under 72 h of wear: no output, never retried
                n_fail += 1
                rp._write_failed_sentinel(sid, out_dir, "no usable output")
                logger.warning(f"{sid} no usable output")
        except Exception as e:  # noqa: BLE001 - one participant must not stop the run
            n_fail += 1
            rp._write_failed_sentinel(sid, out_dir, f"{type(e).__name__}: {e}")
            logger.error(f"{sid} failed: {e}")
        finally:
            _cleanup(work, seqn)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    remaining = sum(not done(f"{int(s)}_0") for s in todo["seqn"])
    logger.info(f"ok={n_ok} failed={n_fail} remaining={remaining}")
    if remaining == 0:
        i, n = shard
        (out_dir / f"_DONE_shard_{i}_of_{n}").write_text("done\n", encoding="utf-8")
    return remaining


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort-csv", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--shard", default="0/1", type=_parse_shard, help="i/n (default 0/1)")
    ap.add_argument("--weights-dir", type=Path, default=None,
                    help="ElderNet weights (default: weights_dir in config/paths.yaml)")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run(a.cohort_csv, a.out_dir, a.work_dir, a.shard, a.weights_dir, a.min_free_gb)


if __name__ == "__main__":
    main()
