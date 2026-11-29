"""One example MAP recording for Figure 1, panels a-c: inputs and drawing helpers.

Ports rush_pipeline runs/figures/fig_pipeline_under_hood.py (the panels Fig. 1 reuses).
The recording is named by the gitignored config key map.fig1_recording (<projid>_<visit>);
its raw file is found under map.raw_dir and its bout and window tables under
map.features_dir/<device>/. Everything is read in place: nothing participant-level is
written by this module.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from dlgait.extraction.io_utils import parse_subject_id
from dlgait.extraction.preprocessing import compute_enmo

DEVICE_DIRS = ("axivity", "axivity_2024new", "geneactive")
TARGET_FS = 30
A_EPOCH = 60          # seconds per bin in panel a; the caption quotes this

GAIT_C = "#CC6677"
SIG_C = "#4477AA"
GREY = "#9A9A9A"
BOUT_C = "#E7B3BD"    # every detected bout in panel b
PICK_C = "#C1272D"    # the one bout characterized in panel c


def resolve_inputs(paths):
    """Raw file, bout table and window table of the configured example recording."""
    rec = paths.map.fig1_recording
    if not rec:
        raise FileNotFoundError(
            "Figure 1 needs config key map.fig1_recording (<projid>_<visit>); not set")
    projid, visit = rec.split("_")
    pats = {f"*_{projid}_{visit}_*", f"*_{int(projid)}_{visit}_*"}
    raw = sorted({p for pat in pats for p in Path(paths.map.raw_dir).rglob(pat)
                  if p.name.endswith(".cwa.gz") and parse_subject_id(str(p)) == rec})
    if len(raw) != 1:
        raise FileNotFoundError(f"expected one raw .cwa.gz for the Figure 1 recording, "
                                f"found {len(raw)}")
    hits = [Path(paths.map.features_dir) / d for d in DEVICE_DIRS
            if (Path(paths.map.features_dir) / d / "bouts" / f"{rec}.csv").exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected the Figure 1 bout table in exactly one device "
                                f"folder, found {len(hits)}")
    bouts = pd.read_csv(hits[0] / "bouts" / f"{rec}.csv")
    wins = pd.read_csv(hits[0] / "windows" / f"{rec}.csv")
    bouts["start_time"] = pd.to_datetime(bouts["start_time"]).dt.tz_localize(None)
    bouts["end_time"] = bouts["start_time"] + pd.to_timedelta(bouts["duration_sec"], "s")
    wins["window_start_time"] = pd.to_datetime(
        wins["window_start_time"]).dt.tz_localize(None)
    return dict(rec=rec, raw_path=raw[0], bouts=bouts, windows=wins)


def load_signal(raw_path):
    """Calibrated 30 Hz triaxial signal (actipy calibration, non-wear flagging, resample);
    edge days kept so the bouts can be located on the untrimmed timeline."""
    import actipy
    df, _ = actipy.reader.read_device(str(raw_path), calibrate_gravity=True,
                                      detect_nonwear=True, resample_hz=TARGET_FS,
                                      verbose=False)
    acc = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    return acc, pd.Timestamp(df.index[0]).tz_localize(None), float(TARGET_FS)


def check_alignment(d, acc, t0, fs, rng_seed=0):
    """Within-bout vector-magnitude SD against duration-matched random wear windows:
    proves the bout timestamps locate walking in this raw file (NaN = non-wear excluded)."""
    rng = np.random.default_rng(rng_seed)
    vm = np.linalg.norm(acc, axis=1)
    b = d["bouts"][d["bouts"].duration_sec >= 30]
    if b.empty:
        raise ValueError("no bout lasts 30 s, so alignment cannot be tested")
    s0 = (b.start_time - t0).dt.total_seconds().to_numpy()
    e0 = (b.end_time - t0).dt.total_seconds().to_numpy()

    def seg_sd(i0, i1):
        seg = vm[int(max(i0, 0)):int(min(i1, len(vm)))]
        seg = seg[~np.isnan(seg)]
        return seg.std() if len(seg) > 30 else np.nan

    obs = np.nanmean([seg_sd(a * fs, z * fs) for a, z in zip(s0, e0)])
    null = []
    for dsec in rng.choice(e0 - s0, 400):
        a = rng.integers(0, max(len(vm) - int(dsec * fs) - 1, 1))
        x = seg_sd(a, a + dsec * fs)
        if not np.isnan(x):
            null.append(x)
    null = np.array(null)
    if null.size == 0 or not np.isfinite(obs) or null.mean() <= 0:
        raise ValueError("alignment null is degenerate (flat or all non-wear signal)")
    ratio = obs / null.mean()
    return dict(ratio=ratio, passes=bool(ratio > 1.5))


def pick_bout(d, min_s=40, max_s=70):
    """The bout closest to the recording's median speed, long enough to show."""
    b = d["bouts"]
    if b.empty:
        raise ValueError("no bouts to draw")
    med = b.speed.median()
    c = b[(b.duration_sec >= min_s) & (b.duration_sec <= max_s)]
    if c.empty:
        c = b[b.duration_sec >= min_s]
    if c.empty:
        c = b.nlargest(1, "duration_sec")
    return c.iloc[(c.speed - med).abs().argsort().iloc[0]]


def panel_a(ax, acc, t0, fs, day, epoch=A_EPOCH):
    """One day of wrist acceleration (ENMO) in `epoch`-second bins."""
    fs = int(fs)
    i0 = int((day - t0).total_seconds() * fs)
    i1 = int((day + pd.Timedelta(days=1) - t0).total_seconds() * fs)
    i0, i1 = max(i0, 0), min(i1, len(acc))
    enmo = compute_enmo(np.nan_to_num(acc[i0:i1]))
    k = (len(enmo) // (fs * epoch)) * fs * epoch
    if k == 0:
        raise ValueError(f"chosen day holds less than one {epoch} s epoch of signal")
    binned = enmo[:k].reshape(-1, fs * epoch).mean(axis=1)
    tstart = t0 + pd.Timedelta(seconds=i0 / fs)
    t = tstart + pd.to_timedelta(np.arange(len(binned)) * epoch, "s")
    ax.fill_between(t, binned, color=SIG_C, lw=0, alpha=0.9)
    ax.set_xlim(day, day + pd.Timedelta(days=1))
    ax.set_ylim(0, binned.max() * 1.08)
    ax.set_ylabel("Acceleration\nmagnitude (mg)")
    ax.tick_params(labelbottom=False)


def panel_b(ax, d, day, bout):
    """The walking bouts detected that day, on the same time axis as a."""
    b = d["bouts"]
    end = day + pd.Timedelta(days=1)
    sel = b[(b.end_time > day) & (b.start_time < end)]
    for st, e in zip(sel.start_time, sel.end_time):
        ax.axvspan(max(st, day), min(e, end), ymin=0.1, ymax=0.9,
                   facecolor=BOUT_C, lw=0.5, edgecolor=BOUT_C)
    ax.axvspan(bout.start_time, bout.end_time, ymin=0.0, ymax=1.0,
               facecolor=PICK_C, lw=2.0, edgecolor=PICK_C, zorder=3)
    ax.set_xlim(day, end)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    ax.set_xlabel("Time of day", loc="left")
    return len(sel)


def panel_c(ax, axv, d, acc, t0, fs, bt, sizes):
    """One bout at 30 Hz with four non-overlapping 10 s windows and their outputs.
    No per-step markers: step count is a per-window network output."""
    fs = int(fs)
    i0 = int((bt.start_time - t0).total_seconds() * fs)
    i1 = i0 + int(bt.duration_sec * fs)
    vm = np.linalg.norm(np.nan_to_num(acc[max(i0, 0):min(i1, len(acc))]), axis=1)
    t = np.arange(len(vm)) / fs
    ax.plot(t, vm, color=SIG_C, lw=0.4)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.set_ylabel("Wrist accel.\n(vector magnitude, g)")
    ax.set_xlabel("Time within bout (s)")
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color(PICK_C)
        ax.spines[s].set_linewidth(1.0)
    w = d["windows"]
    w = w[w.bout_id == bt.bout_id].reset_index(drop=True)
    if w.empty:
        raise ValueError("the drawn bout has no windows")
    show = w.iloc[::10].head(4)          # 10 s windows at a 1 s stride
    for j, (_, r) in enumerate(show.iterrows()):
        s = (r.window_start_time - bt.start_time).total_seconds()
        ax.axvspan(s, s + 10, color=GAIT_C, alpha=0.18 if j % 2 == 0 else 0.07, lw=0)
        ax.text(s + 5, 0.98, f"w{j + 1}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=sizes["win"], weight="bold", color=GAIT_C)
    axv.axis("off")
    rows = [("speed (m/s)", "speed", "{:.2f}"),
            ("cadence (steps/min)", "cadence", "{:.0f}"),
            ("stride length (m)", "gait_length_indirect", "{:.2f}"),
            ("regularity", "regularity_eldernet", "{:.2f}"),
            ("arm swing (g)", "arm_swing_amplitude", "{:.2f}")]
    axv.text(0, 1.0, "per 10 s window", fontsize=sizes["head"], weight="bold",
             transform=axv.transAxes, va="top")
    for j, (lab, col, fmt) in enumerate(rows):
        y = 0.86 - j * 0.175
        axv.text(0, y, lab, fontsize=sizes["row"], weight="bold", color="0.2",
                 transform=axv.transAxes, va="top")
        vals = "  ".join(fmt.format(v) for v in show[col].to_numpy())
        axv.text(0, y - 0.08, vals, fontsize=sizes["row"], weight="bold",
                 family=sizes["family"], transform=axv.transAxes, va="top")
    return len(w), len(show)
