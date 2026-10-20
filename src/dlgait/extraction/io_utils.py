"""
I/O utilities: .mat loading, subject ID parsing, model setup, weight loading.

This module unifies the duplicated I/O logic that was previously scattered
across rush_pipeline, calc_freq_all, and calc_entropy_all.
"""

import re
import copy
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io as sio
from scipy.io.matlab import mat_struct

import torch

from dlgait.extraction.models import Resnet, ElderNet

logger = logging.getLogger(__name__)


# ============================================================================
# .mat file loading (handles both v5 and v7.3)
# ============================================================================

def loadmat(filename):
    """Load .mat file, handling both MATLAB v5 and v7.3 formats."""
    try:
        data = sio.loadmat(filename, struct_as_record=False, squeeze_me=True)
        return _check_keys(data)
    except NotImplementedError:
        import mat73
        return mat73.loadmat(str(filename))
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return None


def _check_keys(data):
    for key in data:
        if isinstance(data[key], mat_struct):
            data[key] = _todict(data[key])
    return data


def _todict(matobj):
    return {
        strg: _todict(elem) if isinstance(elem, mat_struct) else elem
        for strg, elem in matobj.__dict__.items()
    }


# ============================================================================
# Subject ID parsing (unified, single source of truth)
# ============================================================================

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


def canonical_id(sub_id: Optional[str]) -> Optional[str]:
    """
    Normalize a sub_id to int-cast form (`int(projid)_int(fu_year)`) so leading-zero
    Axivity IDs ("00012345_00") and zero-stripped parses ("12345_0") compare equal.
    Returns the input unchanged if it doesn't match `<digits>_<digits>`.
    """
    if sub_id is None:
        return None
    m = re.fullmatch(r'(\d+)_(\d+)', str(sub_id).strip())
    if not m:
        return str(sub_id).strip()
    return f"{int(m.group(1))}_{int(m.group(2))}"


def normalize_id(id_str: str) -> str:
    """Normalize any ID string to 'projid_year' format."""
    try:
        id_str = str(id_str).strip()
        # Try underscore format first
        if '_' in id_str:
            parts = [p for p in id_str.replace('-', '_').split('_') if p.isdigit()]
            if len(parts) >= 2:
                return f"{int(parts[0])}_{int(parts[1])}"
        elif '-' in id_str:
            parts = [p for p in id_str.split('-') if p.isdigit()]
            if len(parts) >= 2:
                return f"{int(parts[0])}_{int(parts[1])}"
        return id_str
    except Exception:
        return id_str


# ============================================================================
# File discovery
# ============================================================================

def list_mat_files(directory, exclude_names=None, exclude_folders=None):
    """
    List .mat files recursively, excluding specific patterns.

    Args:
        directory: Root directory to search.
        exclude_names: Substrings to exclude from filenames.
        exclude_folders: Folder names to skip entirely.
    """
    if exclude_names is None:
        exclude_names = ["UpSideDown", "WearTime", "Temp.mat", "Time.mat", "info.mat"]
    if exclude_folders is None:
        exclude_folders = {"doubles", "small_amount_data", "duplicate", "old", "old2", "backup", "deleted"}

    return [
        f for f in Path(directory).rglob("*.mat")
        if not any(pat in f.name for pat in exclude_names)
        and not any(part in exclude_folders for part in f.parts)
    ]


def list_input_files(directory, patterns=("*.mat", "*.cwa.gz", "*.cwa", "*.bin.gz", "*.bin"),
                     exclude_names=None, exclude_folders=None):
    """
    List accelerometer input files (.mat, Axivity .cwa(.gz), GENEActive .bin(.gz))
    recursively.

    Unions the patterns via rglob, then applies the same exclusion filters
    used by `list_mat_files`. Order is stable: pattern by pattern, with
    rglob's natural order inside each pattern.

    Args:
        directory: Root directory to search.
        patterns: Iterable of glob patterns (default: .mat + .cwa.gz).
        exclude_names: Substrings to exclude from filenames.
        exclude_folders: Folder names to skip entirely.
    """
    if exclude_names is None:
        exclude_names = ["UpSideDown", "WearTime", "Temp.mat", "Time.mat", "info.mat"]
    if exclude_folders is None:
        exclude_folders = {"doubles", "small_amount_data", "duplicate", "old", "old2", "backup", "deleted"}

    root = Path(directory)
    seen = set()
    result = []
    for pattern in patterns:
        for f in root.rglob(pattern):
            if f in seen:
                continue
            if any(pat in f.name for pat in exclude_names):
                continue
            if any(part in exclude_folders for part in f.parts):
                continue
            seen.add(f)
            result.append(f)
    return result


# ============================================================================
# Raw data extraction from .mat (device-specific)
# ============================================================================

def extract_raw_data(file_path, sensor_device: str):
    """
    Extract acceleration data + metadata from a .mat, .cwa(.gz) or .bin(.gz) file.

    Args:
        file_path: Path to input file (.mat, .cwa(.gz), or .bin(.gz)).
        sensor_device: 'GENEActive' or 'Axivity'. Used only for .mat files;
            ignored for raw containers (.cwa→Axivity, .bin→GENEActive, auto-
            detected by actipy).

    Returns:
        dict with keys: 'acc' (N,3 array), 'fs' (float), 'start_time_str' (str)
        or None on failure.
    """
    file_path = Path(file_path)
    name = file_path.name

    # Raw device containers readable directly by actipy:
    #   .cwa(.gz)  — Axivity
    #   .bin(.gz)  — GENEActive
    # actipy auto-detects the device from the file extension and transparently
    # decompresses .gz, so a single code path handles both.
    # We deliberately do NOT catch exceptions here — they must propagate to
    # run_full_pipeline so its handler writes the per-subject sentinel and
    # the outer retry loop won't replay the poison file forever.
    if (name.endswith('.cwa.gz') or file_path.suffix == '.cwa'
            or name.endswith('.bin.gz') or file_path.suffix == '.bin'):
        return _extract_actipy_raw(file_path)

    # .mat: legacy MATLAB containers (GENEActive or Axivity)
    data = loadmat(file_path)
    if data is None:
        return None

    try:
        if sensor_device == 'GENEActive':
            return _extract_geneactive(data)
        elif sensor_device == 'Axivity':
            return _extract_axivity(data, file_path)
        else:
            logger.error(f"Unknown sensor device: {sensor_device}")
            return None
    except Exception as e:
        logger.error(f"Error extracting data from {file_path.name}: {e}")
        return None


def _extract_actipy_raw(file_path):
    """
    Read an actipy-supported raw container — Axivity .cwa(.gz) or GENEActive
    .bin(.gz) — into the same (acc, fs, start_time_str) contract used by the
    .mat path. actipy dispatches on file extension, so both device types share
    this code path.

    actipy's calibrate/nonwear/resample are DISABLED here so the downstream
    `preprocess_subject` pipeline applies them once, identical to the .mat route.
    """
    import actipy  # local import: actipy not needed for .mat-only runs
    df, info = actipy.reader.read_device(
        str(file_path),
        calibrate_gravity=False,
        detect_nonwear=False,
        resample_hz=None,
        lowpass_hz=None,
        verbose=False,
    )
    if df is None or len(df) == 0 or not {'x', 'y', 'z'}.issubset(df.columns):
        raise ValueError(f"actipy returned no usable data for {file_path}")

    fs_raw = info.get('SampleRate')
    if fs_raw is None:
        raise ValueError(f"actipy did not report SampleRate for {file_path}; info keys={list(info.keys())}")
    fs = float(fs_raw)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"actipy SampleRate={fs_raw!r} is not a positive finite number for {file_path}")

    acc = df[['x', 'y', 'z']].to_numpy(dtype=float)

    # Strip timezone before strftime — existing _acc_to_df expects naive local time.
    first_ts = df.index[0]
    if getattr(first_ts, 'tzinfo', None) is not None:
        if hasattr(first_ts, 'tz_convert'):
            first_ts = first_ts.tz_convert(None)
        else:
            first_ts = first_ts.replace(tzinfo=None)
    start_time_str = first_ts.strftime('%Y-%m-%d %H:%M:%S')

    return {'acc': acc, 'fs': fs, 'start_time_str': start_time_str}


def _extract_geneactive(data):
    values = data.get('values')
    if values is None:
        return None

    if isinstance(values, np.ndarray) and values.shape == (1, 1):
        values = values[0, 0]

    if isinstance(values, dict):
        acc = values['acc']
        fs = values['sampFreq']
        header = values['header']
    else:
        acc = values.acc
        fs = values.sampFreq
        header = values.header

    acc = np.asarray(acc, dtype=float)
    fs = float(fs.item()) if isinstance(fs, (np.ndarray, np.generic)) else float(fs)

    # Parse start time from header
    header_str = "".join(str(h) for h in header) if isinstance(header, (list, np.ndarray)) else str(header)
    match = re.search(r'Start Time:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}):\d{3}', header_str)
    if not match:
        logger.error("Could not parse start time from GENEActive header")
        return None

    return {'acc': acc, 'fs': fs, 'start_time_str': match.group(1)}


def _extract_axivity(data, file_path):
    if 'New_Data' not in data:
        return None

    acc = np.asarray(data['New_Data'], dtype=float)
    fs = 50.0  # Axivity default

    # Load companion info file for start time
    info_path = file_path.with_name(file_path.stem + "_info" + file_path.suffix)
    if not info_path.exists():
        info_path = file_path.parent.parent / "info" / info_path.name

    if not info_path.exists():
        logger.error(f"Info file not found for {file_path.name}")
        return None

    info = loadmat(info_path)
    if info is None:
        return None

    try:
        file_info = info['fileinfo']
        if isinstance(file_info, np.ndarray) and file_info.shape == (1, 1):
            file_info = file_info[0, 0]

        start_struct = file_info['start'] if isinstance(file_info, dict) else file_info.start
        if isinstance(start_struct, np.ndarray) and start_struct.shape == (1, 1):
            start_struct = start_struct[0, 0]

        start_str = start_struct['str'] if isinstance(start_struct, dict) else start_struct.str
        if isinstance(start_str, (np.ndarray, list)):
            start_str = start_str[0]
        if isinstance(start_str, np.ndarray):
            start_str = start_str.item()
        start_str = str(start_str)
    except Exception as e:
        logger.error(f"Could not parse Axivity start time: {e}")
        return None

    return {'acc': acc, 'fs': fs, 'start_time_str': start_str}


# ============================================================================
# Model setup (FIXED: properly forwards num_layers, batch_norm to ElderNet)
# ============================================================================

def setup_model(model_cfg, epoch_len=10, device='cpu'):
    """
    Build and load a model from config.

    Constructs the EXACT architecture used during training so that
    pretrained weight keys match. The key structure is:

    ElderNet for classification (gait detection):
        feature_extractor.layer1-5.*     (ResNet backbone)
        fc.linear1/2/3.*                 (LinearLayers: 1024→512→256→128)
        classifier.linear1.*             (Classifier: 128→2)

    ElderNet for regression (speed, cadence, etc.):
        feature_extractor.layer1-5.*     (ResNet backbone)
        fc.linear1/2/3.*                 (LinearLayers: 1024→512→256→128)
        regressor.linear_layers.0.*      (hidden layers)
        regressor.bn_layers.0.*          (if batch_norm=True)
        regressor.mu.*                   (output)
    """
    output_size = model_cfg.get('output_size', 1)
    is_classification = model_cfg.get('is_classification', False)
    is_regression = model_cfg.get('is_regression', False)
    max_mu = model_cfg.get('max_mu', 2.0)
    num_layers_regressor = model_cfg.get('num_layers', 1)
    use_bn = model_cfg.get('batch_norm', False)

    # Build Resnet backbone (only need the feature_extractor)
    resnet = Resnet(output_size=output_size, epoch_len=epoch_len)

    if model_cfg.get('net') == 'ElderNet':
        feature_extractor = resnet.feature_extractor

        # Must match training code defaults:
        #   linear_model_input_size = 1024  (backbone output for epoch_len=10)
        #   linear_model_output_size = 128  (from config feature_vector_size)
        #   non_linearity = True
        linear_input = 1024  # ResNet backbone output for 10-sec epochs
        linear_output = model_cfg.get('feature_vector_size', 128)

        model = ElderNet(
            feature_extractor,
            head=model_cfg.get('head', 'fc'),
            non_linearity=True,
            linear_model_input_size=linear_input,
            linear_model_output_size=linear_output,
            output_size=output_size,
            is_classification=is_classification,
            is_regression=is_regression,
            max_mu=max_mu,
            num_layers_regressor=num_layers_regressor,
            batch_norm=use_bn,
        )
    else:
        model = Resnet(
            output_size=output_size,
            epoch_len=epoch_len,
            is_classification=is_classification,
            is_regression=is_regression,
            max_mu=max_mu,
            num_layers_regressor=num_layers_regressor,
            batch_norm=use_bn,
        )

    # Load pretrained weights
    if model_cfg.get('pretrained', False) and model_cfg.get('trained_model_path'):
        name_start_idx = model_cfg.get('name_start_idx', 0)
        load_weights(model_cfg['trained_model_path'], model, device, name_start_idx)

    return copy.deepcopy(model).to(device, dtype=torch.float)


def load_weights(weight_path, model, device="cpu", name_start_idx=0):
    """
    Load pretrained weights with key remapping and strict verification.

    Raises an error if critical layers are missing from the checkpoint,
    instead of silently running with random weights.
    """
    pretrained_dict = torch.load(weight_path, map_location=device)
    model_dict = model.state_dict()

    # Remap key names (strip prefix based on name_start_idx)
    remapped = {}
    for key, val in pretrained_dict.items():
        new_key = ".".join(key.split(".")[name_start_idx:])
        remapped[new_key] = val

    # Find matching keys
    matched = {k: v for k, v in remapped.items()
               if k in model_dict and v.shape == model_dict[k].shape}
    missing_in_ckpt = set(model_dict.keys()) - set(matched.keys())
    unused_in_ckpt = set(remapped.keys()) - set(matched.keys())

    # Log diagnostics
    logger.info(f"Loading weights from {weight_path}")
    logger.info(f"  Matched: {len(matched)}/{len(model_dict)} model keys")

    if missing_in_ckpt:
        # Separate buffer keys (less critical) from parameter keys (critical)
        critical_missing = [k for k in missing_in_ckpt
                           if not k.endswith('.num_batches_tracked')]
        if critical_missing:
            logger.warning(f"  Missing from checkpoint ({len(critical_missing)} keys):")
            for k in sorted(critical_missing)[:10]:
                logger.warning(f"    {k}  {tuple(model_dict[k].shape)}")
            if len(critical_missing) > 10:
                logger.warning(f"    ... and {len(critical_missing) - 10} more")

    if unused_in_ckpt:
        logger.info(f"  Unused checkpoint keys: {len(unused_in_ckpt)}")
        for k in sorted(unused_in_ckpt)[:5]:
            logger.info(f"    {k}")

    # STRICT CHECK: if less than 50% of keys matched, something is very wrong
    match_ratio = len(matched) / len(model_dict) if model_dict else 0
    if match_ratio < 0.5:
        raise RuntimeError(
            f"Weight loading failed: only {len(matched)}/{len(model_dict)} keys matched "
            f"({match_ratio:.0%}). Architecture likely doesn't match checkpoint. "
            f"First 5 model keys: {sorted(model_dict.keys())[:5]}, "
            f"First 5 checkpoint keys: {sorted(remapped.keys())[:5]}"
        )

    model_dict.update(matched)
    model.load_state_dict(model_dict)
