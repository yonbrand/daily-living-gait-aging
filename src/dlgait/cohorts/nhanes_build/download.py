"""Download the public NHANES 2011-2014 files the build reads.

    python -m dlgait.cohorts.nhanes_build.download --cache-dir <dir> [--no-physionet]

<cache-dir> receives the XPT files ({CODE}.xpt), the two linked mortality files and,
unless --no-physionet, the two PhysioNet minute grids (271 MB). A manifest.json with
the size and SHA-256 of every file is written so a later re-download can be checked
against it. dlgait.cohorts.nhanes.load_design reads DEMO_G/H.xpt from
<paths.nhanes.dir>/_cache, so pointing --cache-dir there serves both.

Sources (public, no registration):
  XPT        https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{CODE}.xpt
  mortality  NCHS public-use linked mortality files, 2019 release (fixed width)
  minute     PhysioNet "Minute level step counts and physical activity data from
             NHANES 2011-2014" v1.0.0 (CDC PAXMTSM and PAXPREDM, CC0)
  raw 80 Hz  https://ftp.cdc.gov/pub/pax_{g,h}/{SEQN}.tar.bz2 (fetched by `extract`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import ssl
import time
import urllib.request
from pathlib import Path

import certifi

from dlgait.cohorts.nhanes_build import CYCLES

CDC_XPT = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{code}.xpt"
LMF_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
LMF_FILES = {"2011-2012": "NHANES_2011_2012_MORT_2019_PUBLIC.dat",
             "2013-2014": "NHANES_2013_2014_MORT_2019_PUBLIC.dat"}
PHYSIONET_BASE = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.0/"
PHYSIONET_FILES = {"mims": "nhanes_1440_PAXMTSM.csv.xz", "pred": "nhanes_1440_PAXPREDM.csv.xz"}
RAW_BASE = "https://ftp.cdc.gov/pub"

# XPT file stems per cycle. CFQ (cognition, 60+) was fielded in 2011-2012 only.
XPT_STEMS = ("DEMO", "PFQ", "CFQ", "PAXHD", "MGX", "BMX", "SMQ")
NO_CFQ = {"2013-2014"}

XPT_MAGIC = b"HEADER RECORD"
BZIP2_MAGIC = b"BZh"
UA = {"User-Agent": "Mozilla/5.0 (research)"}
# ftp.cdc.gov fails default certificate verification in many environments.
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def xpt_code(stem: str, cycle: str) -> str | None:
    if stem == "CFQ" and cycle in NO_CFQ:
        return None
    return f"{stem}_{CYCLES[cycle]['suffix']}"


def xpt_url(code: str, cycle: str) -> str:
    return CDC_XPT.format(year=CYCLES[cycle]["year"], code=code)


def _head_ok(path: Path, magic: bytes | None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if magic is None:
        return True
    with open(path, "rb") as f:
        return magic in f.read(80)


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=120) as r:
        return int(r.headers.get("Content-Length", 0))


def fetch(url: str, dest: Path, magic: bytes | None = None, check_size=False,
          force=False, retries=2) -> Path:
    """Download url to dest through a .part file, renamed only after the content
    check (magic bytes, and the server's Content-Length when check_size). An existing
    file that passes the same check is kept unless force."""
    dest = Path(dest)
    want = _remote_size(url) if check_size else 0
    if not force and _head_ok(dest, magic) and (not want or dest.stat().st_size == want):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=600) as r, \
                    open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            if not _head_ok(tmp, magic):
                raise RuntimeError("unexpected content (error page or truncated file)")
            if want and tmp.stat().st_size != want:
                raise RuntimeError(f"got {tmp.stat().st_size} bytes, expected {want}")
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - retry transient network errors
            last = e
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def fetch_xpt(stem: str, cycle: str, cache_dir: Path, force=False) -> Path | None:
    """Path of {stem}_{G|H}.xpt in cache_dir, downloaded if absent; None when the
    file does not exist for this cycle."""
    code = xpt_code(stem, cycle)
    if code is None:
        return None
    return fetch(xpt_url(code, cycle), Path(cache_dir) / f"{code}.xpt", XPT_MAGIC,
                 force=force)


def fetch_mortality(cycle: str, cache_dir: Path, force=False) -> Path:
    fn = LMF_FILES[cycle]
    return fetch(LMF_BASE + fn, Path(cache_dir) / fn, force=force)


def fetch_physionet(key: str, cache_dir: Path, force=False) -> Path:
    fn = PHYSIONET_FILES[key]
    return fetch(PHYSIONET_BASE + fn, Path(cache_dir) / fn, check_size=True, force=force)


def raw_url(seqn: int, cycle: str) -> str:
    return f"{RAW_BASE}/{CYCLES[cycle]['pax']}/{seqn}.tar.bz2"


def fetch_raw(seqn: int, cycle: str, dest_dir: Path) -> Path:
    """One participant's raw 80 Hz archive (10-230 MB)."""
    return fetch(raw_url(seqn, cycle), Path(dest_dir) / f"{seqn}.tar.bz2", BZIP2_MAGIC,
                 force=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(cache_dir: Path, physionet=True, force=False) -> dict:
    files = []
    for cycle in CYCLES:
        for stem in XPT_STEMS:
            p = fetch_xpt(stem, cycle, cache_dir, force)
            if p is not None:
                files.append(p)
        files.append(fetch_mortality(cycle, cache_dir, force))
    if physionet:
        files += [fetch_physionet(k, cache_dir, force) for k in PHYSIONET_FILES]
    manifest = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    with open(Path(cache_dir) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--no-physionet", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download cached files")
    a = ap.parse_args()
    m = download_all(a.cache_dir, physionet=not a.no_physionet, force=a.force)
    for name, v in m.items():
        print(f"  {name:45s} {v['bytes']:>12,d}  {v['sha256'][:16]}")
    print(f"[download] {len(m)} files -> {a.cache_dir}")


if __name__ == "__main__":
    main()
