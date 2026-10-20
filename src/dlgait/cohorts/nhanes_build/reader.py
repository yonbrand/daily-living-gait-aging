"""Read one NHANES raw 80 Hz archive into the extraction input contract
{'acc': (N, 3) float in g, 'fs': float, 'start_time_str': str}.

NHANES PAX80: ActiGraph GT3X+, non-dominant wrist, 80 Hz, calibrated g. An archive
extracts to hourly GT3XPLUS-AccelerationCalibrated-*.sensor.csv files with header
HEADER_TIMESTAMP,X,Y,Z; dates are de-identified to the year 2000 with the clock time
of day kept.
"""
from __future__ import annotations

import gzip
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

NHANES_FS = 80.0
ACCEL_GLOB = "GT3XPLUS-AccelerationCalibrated-*.sensor.csv*"
TS_CANDIDATES = ("HEADER_TIMESTAMP", "TIMESTAMP", "TIME")
AXIS_CANDIDATES = ("X", "Y", "Z")
MIN_COVERAGE = 0.5     # share of the recording span that must hold data


def _is_within(base, target) -> bool:
    base, target = os.path.realpath(base), os.path.realpath(target)
    return target == base or target.startswith(base + os.sep)


def safe_extract(archive, dest_dir) -> int:
    """Extract a .tar.bz2 into a fresh dest_dir, rejecting members that escape it or
    are not plain files or folders. Returns the member count."""
    dest_dir = str(dest_dir)
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir)
    with tarfile.open(archive, "r:bz2") as tf:
        members = tf.getmembers()
        for m in members:
            if not _is_within(dest_dir, os.path.join(dest_dir, m.name)):
                raise RuntimeError(f"unsafe path in {archive}: {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise RuntimeError(f"non-regular member in {archive}: {m.name!r}")
        tf.extractall(dest_dir)
    return len(members)


def _open_text(path):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") \
        else open(path, "rt", errors="replace")


def _looks_like_header(line: str) -> bool:
    up = line.upper().replace(" ", "")
    if "," not in up:
        return False
    has_ts = ("HEADER_TIMESTAMP" in up) or ("TIMESTAMP" in up)
    has_xyz = ("X,Y,Z" in up) or ("X," in up and "Y," in up and "Z" in up)
    return (has_ts and has_xyz) or up.startswith("X,Y,Z")


def _find_header_row(path, max_scan=200) -> int:
    with _open_text(path) as f:
        for i, line in enumerate(f):
            if _looks_like_header(line):
                return i
            if i >= max_scan:
                break
    return 0


def _read_one(path):
    """(first timestamp, last timestamp, (n, 3) array) of one hourly file."""
    hdr = _find_header_row(path)
    head = pd.read_csv(path, skiprows=hdr, nrows=0)
    cols = {c.upper().strip(): c for c in head.columns}
    ts_col = next((cols[c] for c in TS_CANDIDATES if c in cols), None)
    axis_cols = [cols[a] for a in AXIS_CANDIDATES if a in cols]
    if ts_col is None or len(axis_cols) != 3:
        raise RuntimeError(f"{os.path.basename(path)}: no HEADER_TIMESTAMP,X,Y,Z columns "
                           f"(saw {list(head.columns)})")
    df = pd.read_csv(path, skiprows=hdr, usecols=[ts_col] + axis_cols)
    df = df[[ts_col] + axis_cols]
    if len(df) == 0:
        raise RuntimeError(f"{os.path.basename(path)}: no data rows")
    return str(df[ts_col].iloc[0]), str(df[ts_col].iloc[-1]), df[axis_cols].to_numpy(float)


def read_nhanes_subject(subj_dir) -> dict:
    """Concatenate the hourly files on a uniform 80 Hz grid, each block placed at its
    clock position so the downstream start + i / fs time stays aligned with the time
    of day; gaps are forward/backward filled (static signal, read as non-wear)."""
    files = sorted(str(p) for p in Path(subj_dir).rglob(ACCEL_GLOB))
    if not files:
        raise FileNotFoundError(f"no {ACCEL_GLOB} files under {subj_dir}")
    parts = [_read_one(fp) for fp in files]
    parts.sort(key=lambda p: pd.to_datetime(p[0]))
    first = pd.to_datetime(parts[0][0])
    last_end = max(pd.to_datetime(p[1]) for p in parts)

    n_grid = int(round((last_end - first).total_seconds() * NHANES_FS)) + 1
    acc = np.full((n_grid, 3), np.nan, dtype=float)
    for fts, _lts, xyz in parts:
        pos = int(round((pd.to_datetime(fts) - first).total_seconds() * NHANES_FS))
        end = min(pos + len(xyz), n_grid)
        if 0 <= pos < n_grid and end > pos:
            acc[pos:end] = xyz[:end - pos]
    coverage = float(np.isfinite(acc[:, 0]).mean())
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"{os.path.basename(str(subj_dir))}: only {coverage:.0%} of the "
                           f"{(last_end - first).total_seconds() / 86400:.1f}-day span "
                           f"has data")
    acc = pd.DataFrame(acc).ffill().bfill().to_numpy()
    return {"acc": acc, "fs": NHANES_FS,
            "start_time_str": first.strftime("%Y-%m-%d %H:%M:%S"), "coverage": coverage}
