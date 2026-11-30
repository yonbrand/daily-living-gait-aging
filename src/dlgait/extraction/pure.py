"""
Torch- and actipy-free helpers shared by extraction and the display code.

parse_subject_id (re-exported by io_utils) and compute_enmo (re-exported by preprocessing)
live here so that Figure 1 can name and plot a recording without importing the deep-learning
or calibration stack.
"""
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# RUSH MAP/ROS project IDs are exactly 8 digits (leading zeros included, e.g.
# "00012345"). GENEActive .bin filenames are hand-typed during download, so a
# projid of any other length is a typo — e.g. "1234567" is "12345678" with a
# digit dropped. We can't reconstruct the missing digit, but in practice the
# correctly-named sibling recording (same device serial + download timestamp)
# is present, so rejecting the malformed one lets the good one through.
GENEACTIVE_PROJID_DIGITS = 8


def _is_valid_geneactive_projid(projid: str) -> bool:
    """True iff projid is exactly GENEACTIVE_PROJID_DIGITS digits."""
    return projid.isdigit() and len(projid) == GENEACTIVE_PROJID_DIGITS


def parse_subject_id(file_path: str) -> Optional[str]:
    """
    Extract subject ID from filename.
    Handles GENEActive (legacy .mat), Axivity .mat (new), Axivity .cwa(.gz),
    and GENEActive .bin(.gz) raw containers.

    Tolerates two RUSH delivery quirks observed in the 20260511 batch:
      - stray whitespace inside the filename ('12345_ 00012345_03_01012021.cwa.gz')
      - Windows duplicate suffix ' (N)' before the extension
        ('12345_00012345_01_01012021 (1).cwa.gz')
    Both are normalized away before regex matching so the canonical sub_id
    survives intact.

    Returns None for filenames that don't match any known device convention
    (e.g. test recordings like 'woodie_...', or GENEActive files missing the
    follow-up segment like '15656453_left wrist_...') or whose GENEActive
    project ID is not 8 digits (filename typo). The caller skips these.
    """
    name = Path(file_path).name
    # Strip compound extensions (.cwa.gz / .bin.gz) explicitly; Path.stem would
    # only drop the trailing .gz and leave a dangling .cwa/.bin on the ID.
    if name.endswith('.cwa.gz'):
        filename = name[:-len('.cwa.gz')]
    elif name.endswith('.bin.gz'):
        filename = name[:-len('.bin.gz')]
    else:
        filename = Path(file_path).stem

    # Normalize RUSH delivery quirks (see docstring).
    filename = re.sub(r'\s*\(\d+\)\s*$', '', filename)  # strip trailing " (1)" etc.
    filename = re.sub(r'\s+', '', filename)              # strip ALL inner whitespace

    # 1. Axivity Format Check (e.g., 2020_03_12345_00012345_03_01012020)
    # If it starts with a 202X year followed by an underscore, it's Axivity.
    if re.match(r'^20\d{2}_', filename):
        # Skips the first 3 groups (Year, Month, ID), captures the 4th and 5th
        match = re.match(r'^\d{4}_\d+_\d+_(\d+)_(\d+)', filename)
        if match:
            # We skip casting to int() here to preserve the leading zero in "03"
            return f"{match.group(1)}_{match.group(2)}"

    # 2. Axivity .cwa.gz Format Check (year/month carried by parent dirs, not filename)
    # e.g., 12345_00012345_00_01012024  ->  00012345_00 (projid_fu_year)
    match = re.match(r'^\d+_(\d+)_(\d+)_\d+$', filename)
    if match:
        return f"{match.group(1)}_{match.group(2)}"

    # 3. GENEActive Format Check (e.g., 00012345-00-01012018_left wrist_...)
    #    <projid>-<fu> optionally followed by visit date / wrist / serial / timestamp.
    match = re.match(r'^(\d+)[-_](\d+)', filename)
    if match:
        projid = match.group(1)
        if not _is_valid_geneactive_projid(projid):
            logger.warning(
                f"Skipping '{Path(file_path).name}': project ID '{projid}' is not "
                f"{GENEACTIVE_PROJID_DIGITS} digits (likely a filename typo)."
            )
            return None
        # int() cast strips GENEActive leading zeros, matching the legacy .mat route
        # (e.g. "00012345" -> "12345", "00" -> "0").
        return f"{int(projid)}_{int(match.group(2))}"

    # No known device convention matched — return None so the caller skips the file
    # (test recordings, names missing the follow-up segment, etc.).
    logger.warning(f"Skipping '{Path(file_path).name}': could not parse a subject ID.")
    return None


def compute_enmo(acc: np.ndarray) -> np.ndarray:
    """
    Compute ENMO (Euclidean Norm Minus One) in milli-g.
    Assumes calibrated data in 'g' units.
    """
    vm = np.linalg.norm(acc, axis=1)
    enmo = np.clip(vm - 1.0, a_min=0, a_max=None)
    return enmo * 1000  # Convert to mg
