"""
RUSH Gait Analysis Pipeline — Feature Extraction

Processes daily-living accelerometer recordings (GENEActive / Axivity) to extract
gait quality measures using deep learning and signal processing.

Architecture (3 stages):

  Stage 1: Preprocessing    — raw .mat → calibrated, resampled, imputed signal
  Stage 2: Gait Detection   — signal → walking bouts (ElderNet classification)
  Stage 3: Feature Extract  — bouts → window-level & bout-level gait features

Output structure (the device is detected per file: .cwa(.gz) Axivity, .bin(.gz)
GENEActive; .mat files take --device):
  {output}/axivity/ and {output}/geneactive/, each with
    bouts/          — one CSV per recording (bout-level features)
    windows/        — one CSV per recording (window-level features)
    daily_pa/       — one CSV per recording (daily physical activity)
    daily_sleep/    — one CSV per recording (nightly sleep)
    rar/            — one CSV per recording (rest-activity rhythm)

Usage:
    python -m dlgait.extraction.run_pipeline --input <raw_dir> --output <features_dir>
        --weights <weights_dir> [--device Axivity|GENEActive  (only for .mat files)]
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dlgait.extraction.config import Config, load_config
from dlgait.extraction.io_utils import (
    list_input_files, extract_raw_data, parse_subject_id, canonical_id, setup_model,
)
from dlgait.extraction.preprocessing import preprocess_subject, compute_enmo, compute_daily_pa
from dlgait.extraction.sleep_features import compute_sleep_features
from dlgait.extraction.gait_detection import (
    run_gait_detection, window_predictions_to_seconds,
    merge_bouts, detect_bouts,
)
from dlgait.extraction.feature_extraction import extract_features_for_subject

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def load_all_models(cfg, device):
    """Load all models from config and set to eval mode."""
    epoch_len = cfg.pipeline.epoch_len
    model_names = [
        'gait_detection', 'step_count', 'gait_speed',
        'cadence', 'gait_length', 'regularity'
    ]

    models = {}
    for name in model_names:
        logger.info(f"Loading model: {name}")
        model_cfg = cfg.models[name]
        model = setup_model(model_cfg, epoch_len=epoch_len, device=device)
        model.eval()
        models[name] = model

    return models


STAGE_GAIT = 'gait'
STAGE_PA = 'pa'
STAGE_SLEEP = 'sleep'
ALL_STAGES = (STAGE_GAIT, STAGE_PA, STAGE_SLEEP)


def _stage_output_marker(stage: str, subject_id: str, output_dir: Path) -> Path:
    """Path used to detect that a given stage has already been computed."""
    if stage == STAGE_GAIT:
        return output_dir / 'bouts' / f'{subject_id}.csv'
    if stage == STAGE_PA:
        return output_dir / 'daily_pa' / f'{subject_id}.csv'
    if stage == STAGE_SLEEP:
        return output_dir / 'daily_sleep' / f'{subject_id}.csv'
    raise ValueError(f"Unknown stage: {stage}")


def _failed_sentinel(subject_id: str, output_dir: Path) -> Path:
    """Sentinel file marking a permanently-failing input — prevents resume-loop replay."""
    return output_dir / 'failed' / f'{subject_id}.empty'


def _write_failed_sentinel(subject_id: str, output_dir: Path, error: str) -> None:
    path = _failed_sentinel(subject_id, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    import datetime
    path.write_text(f"{datetime.datetime.now().isoformat()}\n{error}\n", encoding='utf-8')


def process_subject(
    file_path,
    models: dict,
    cfg,
    device,
    output_dir: Path,
    stages: set,
    skip_canonical_ids: Optional[set] = None,
    sensor_device: Optional[str] = None,
) -> bool:
    """
    Full pipeline for a single subject: Stages 1-3 + save CSVs.

    Args:
        stages: subset of {'gait', 'pa', 'sleep'} controlling which feature
            families to compute. Preprocessing always runs.
        skip_canonical_ids: optional set of canonical IDs to skip outright
            (used for "already-in-summary" dedup).
        sensor_device: 'Axivity' or 'GENEActive' (see file_device); defaults to
            cfg.sensor_device.

    Returns:
        True if processed successfully, False otherwise.
    """
    subject_id = parse_subject_id(file_path)
    if subject_id is None:
        logger.warning(f"Could not parse subject ID from {file_path}")
        return False

    # Skip if this subject is already represented in the summary CSV
    if skip_canonical_ids is not None and canonical_id(subject_id) in skip_canonical_ids:
        logger.info(f"Skipping {subject_id} (already in summary)")
        return False

    # Skip permanently-failing inputs (prevents resume-loop replay on poison files)
    sentinel = _failed_sentinel(subject_id, output_dir)
    if sentinel.exists():
        logger.info(f"Skipping {subject_id} (previously failed — see {sentinel.name})")
        return False

    # Skip only if every requested stage already has output on disk
    if all(_stage_output_marker(s, subject_id, output_dir).exists() for s in stages):
        logger.info(f"Skipping {subject_id} (already processed for stages: {sorted(stages)})")
        return False

    logger.info(f"Processing {subject_id}: {Path(file_path).name}")

    # STAGE 1 (load): device-specific raw read -> uniform {acc, fs, start_time_str}
    raw_data = extract_raw_data(file_path, sensor_device or cfg.get("sensor_device"))
    if raw_data is None:
        return False

    return process_raw_data(subject_id, raw_data, models, cfg, device, output_dir, stages)


def process_raw_data(
    subject_id: str,
    raw_data: dict,
    models: dict,
    cfg,
    device,
    output_dir: Path,
    stages: set,
) -> bool:
    """Stages 1-3 + save, given a pre-loaded raw_data dict
    {'acc': (N,3), 'fs': float, 'start_time_str': str}.

    Split out of process_subject (pure extraction, RUSH .mat/.cwa behavior
    unchanged) so non-.mat sources -- e.g. NHANES PAX80 via the external_validation
    NHANES reader -- can feed the SAME downstream pipeline. The caller owns
    parse-id / skip / sentinel checks and building raw_data.
    """
    target_fs = cfg.pipeline.resampled_hz
    df_proc = preprocess_subject(
        acc=raw_data['acc'],
        fs=raw_data['fs'],
        start_time_str=raw_data['start_time_str'],
        target_fs=target_fs,
        drop_first_last=cfg.pipeline.get('drop_first_last_days', True),
        min_wear_hours=cfg.pipeline.get('min_wear_hours', 72.0),
        require_all_hours=cfg.pipeline.get('require_all_hours', True),
        max_gap_minutes=cfg.pipeline.get('max_gap_minutes', 180.0),
        detect_nonwear=cfg.pipeline.get('detect_nonwear', True),
        nonwear_patience=cfg.pipeline.get('nonwear_patience', '120m'),
        nonwear_stdtol=cfg.pipeline.get('nonwear_stdtol', 0.013),
    )
    if df_proc is None:
        return False

    processed_acc = df_proc[['x', 'y', 'z']].to_numpy()
    df_index = df_proc.index

    # ENMO is needed by both PA and sleep stages
    need_enmo = (STAGE_PA in stages) or (STAGE_SLEEP in stages)
    enmo_mg = compute_enmo(processed_acc) if need_enmo else None

    # ----- PA stage -----
    daily_pa = None
    num_days = None
    if STAGE_PA in stages:
        daily_pa = compute_daily_pa(enmo_mg, target_fs)
        num_days = daily_pa['num_days']
        if num_days == 0:
            logger.warning(f"{subject_id}: No full days of data")
            # Only abort the whole subject if PA was the only stage left to gate on
            if STAGE_GAIT not in stages and STAGE_SLEEP not in stages:
                return False

    # ----- Sleep stage -----
    sleep = None
    if STAGE_SLEEP in stages:
        sleep = compute_sleep_features(processed_acc, enmo_mg, df_index, target_fs)

    # If gait isn't requested, save what we have and return.
    if STAGE_GAIT not in stages:
        if STAGE_PA in stages and num_days and num_days > 0:
            _save_daily_pa(daily_pa, num_days, subject_id, output_dir)
        if STAGE_SLEEP in stages:
            _save_sleep(sleep, subject_id, output_dir)
        logger.info(f"{subject_id}: Saved non-gait stages {sorted(stages)}")
        return True

    # ================================================================
    # STAGE 2: Gait Detection + Bout Assembly
    # ================================================================
    window_sec = cfg.pipeline.window_sec
    overlap_sec = cfg.pipeline.window_overlap_sec
    window_len = int(target_fs * window_sec)
    step_len = int(target_fs * (window_sec - overlap_sec))

    # Run gait detection
    pred_walk = run_gait_detection(
        processed_acc, models['gait_detection'], device,
        window_len, step_len,
        batch_size=cfg.pipeline.get('inference_batch_size', 512),
        filter_static=cfg.pipeline.get('filter_static_windows', True),
    )

    if len(pred_walk) == 0:
        logger.warning(f"{subject_id}: No gait predictions")
        return False

    # Map to seconds → merge → detect bouts
    second_preds = window_predictions_to_seconds(pred_walk, window_sec)
    merged_preds = merge_bouts(
        second_preds,
        min_bout_sec=cfg.pipeline.min_bout_duration_sec,
        merge_gap_sec=cfg.pipeline.merge_gap_sec,
    )
    bouts = detect_bouts(merged_preds, target_fs)

    if not bouts:
        logger.warning(f"{subject_id}: No walking bouts detected")
        if STAGE_PA in stages and num_days:
            _save_daily_pa(daily_pa, num_days, subject_id, output_dir)
        if STAGE_SLEEP in stages:
            _save_sleep(sleep, subject_id, output_dir)
        _save_empty_bouts(subject_id, output_dir)
        return True

    # Assign day to each bout
    samples_per_day = int(24 * 60 * 60 * target_fs)
    for bout in bouts:
        bout['day'] = bout['start_sample'] // samples_per_day

    # ================================================================
    # STAGE 3: Feature Extraction
    # ================================================================
    quality_models = {k: v for k, v in models.items() if k != 'gait_detection'}

    window_rows, bout_rows = extract_features_for_subject(
        acc=processed_acc,
        df_index=df_index,
        bouts=bouts,
        models=quality_models,
        device=device,
        target_fs=target_fs,
        window_sec=window_sec,
        overlap_sec=overlap_sec,
        batch_size=cfg.pipeline.get('inference_batch_size', 512),
        entropy_cfg=dict(cfg.entropy) if hasattr(cfg, 'entropy') else None,
        frequency_cfg=dict(cfg.frequency) if hasattr(cfg, 'frequency') else None,
    )

    # Add day info to bout rows
    bout_day_map = {b['bout_id']: b['day'] for b in bouts}
    for row in bout_rows:
        row['day'] = bout_day_map.get(row['bout_id'], -1)

    # Build DataFrames
    bout_df = pd.DataFrame(bout_rows)
    window_df = pd.DataFrame(window_rows)

    # Add subject_id
    bout_df.insert(0, 'subject_id', subject_id)
    window_df.insert(0, 'subject_id', subject_id)

    # ================================================================
    # SAVE OUTPUT CSVs
    # ================================================================
    _save_bout_csv(bout_df, subject_id, output_dir)
    _save_window_csv(window_df, subject_id, output_dir)
    if STAGE_PA in stages and num_days:
        _save_daily_pa(daily_pa, num_days, subject_id, output_dir)
    if STAGE_SLEEP in stages:
        _save_sleep(sleep, subject_id, output_dir)

    logger.info(f"{subject_id}: Saved {len(bout_df)} bouts, {len(window_df)} windows")
    return True


# ============================================================================
# File saving helpers
# ============================================================================

def _save_bout_csv(df, subject_id, output_dir):
    path = output_dir / 'bouts' / f'{subject_id}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _save_window_csv(df, subject_id, output_dir):
    path = output_dir / 'windows' / f'{subject_id}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _save_daily_pa(daily_pa, num_days, subject_id, output_dir):
    path = output_dir / 'daily_pa' / f'{subject_id}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in range(num_days):
        row = {'day': d}
        for key in ['daily_pa_mean', 'daily_pa_std', 'tdpa']:
            arr = daily_pa.get(key, np.array([]))
            row[key] = float(arr[d]) if d < len(arr) else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _save_sleep(sleep, subject_id, output_dir):
    """Save per-night HDCZA metrics and subject-level RAR metrics."""
    nightly = sleep.get('nightly', []) or []
    night_path = output_dir / 'daily_sleep' / f'{subject_id}.csv'
    night_path.parent.mkdir(parents=True, exist_ok=True)
    if nightly:
        pd.DataFrame(nightly).to_csv(night_path, index=False)
    else:
        pd.DataFrame(columns=[
            'night', 'sleep_onset_hour', 'wake_time_hour', 'midsleep_hour',
            'spt_hours', 'tst_hours', 'waso_hours', 'sleep_efficiency',
            'awakenings', 'frag_index',
        ]).to_csv(night_path, index=False)

    rar = sleep.get('rar', {}) or {}
    rar_path = output_dir / 'rar' / f'{subject_id}.csv'
    rar_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rar]).to_csv(rar_path, index=False)


def _save_empty_bouts(subject_id, output_dir):
    for subdir in ['bouts', 'windows']:
        path = output_dir / subdir / f'{subject_id}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame().to_csv(path, index=False)


# ============================================================================
# Main entry points
# ============================================================================

RAW_DEVICE = {".cwa": "Axivity", ".bin": "GENEActive"}


def file_device(file_path, mat_device: Optional[str] = None) -> str:
    """Axivity for .cwa(.gz), GENEActive for .bin(.gz). A .mat export carries no
    device marker in its name, so it takes `mat_device` (the --device option)."""
    name = Path(file_path).name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    dev = RAW_DEVICE.get(Path(name).suffix)
    if dev is None:
        dev = mat_device
    if dev is None:
        raise ValueError(f"{Path(file_path).name}: the device of a .mat file must be "
                         f"given with --device")
    return dev


def run_full_pipeline(cfg, stages=None, skip_canonical_ids: Optional[set] = None):
    """Run the feature extraction pipeline on all subjects. Each recording is written
    under <output_path>/<device>/ (axivity or geneactive).

    Args:
        stages: iterable subset of {'gait', 'pa', 'sleep'}. Defaults to all.
        skip_canonical_ids: set of canonical sub_ids to skip outright (dedup gate).
    """
    stages = set(stages) if stages else set(ALL_STAGES)
    unknown = stages - set(ALL_STAGES)
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid: {ALL_STAGES}")
    logger.info(f"Stages enabled: {sorted(stages)}")

    output_dir = Path(cfg.data.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Only spin up CUDA + load DL models when gait is requested
    if STAGE_GAIT in stages:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")
        models = load_all_models(cfg, device)
    else:
        device = torch.device("cpu")
        models = {}
        logger.info("Gait stage disabled — skipping DL model loading")

    # Discover files (.mat, Axivity .cwa(.gz), GENEActive .bin(.gz))
    files = list_input_files(cfg.data.data_path)
    logger.info(f"Found {len(files)} input files to process under {cfg.data.data_path}")
    # resolve every file's device first, so a .mat without --device fails before any work
    sensors = [file_device(f, cfg.get("sensor_device")) for f in files]
    if skip_canonical_ids:
        logger.info(f"Dedup gate: {len(skip_canonical_ids)} canonical IDs from prior summary will be skipped")

    # Process subjects
    n_success = 0
    for file_path, sensor in tqdm(list(zip(files, sensors)), desc="Processing subjects"):
        out_dir = output_dir / sensor.lower()
        out_dir.mkdir(exist_ok=True)
        try:
            success = process_subject(
                file_path, models, cfg, device, out_dir, stages,
                skip_canonical_ids=skip_canonical_ids, sensor_device=sensor,
            )
            if success:
                n_success += 1
        except Exception as e:
            sid = parse_subject_id(file_path) or Path(file_path).name
            logger.error(f"Failed on {file_path}: {e}", exc_info=True)
            try:
                _write_failed_sentinel(sid, out_dir, f"{type(e).__name__}: {e}")
            except Exception as sentinel_err:
                logger.error(f"  (also failed to write sentinel for {sid}: {sentinel_err})")
        finally:
            if STAGE_GAIT in stages and torch.cuda.is_available():
                torch.cuda.empty_cache()

    logger.info(f"Feature extraction complete: {n_success}/{len(files)} subjects")
    logger.info(f"Output saved to: {output_dir}")
    logger.info(f"To compute summary statistics, run:")
    logger.info(f"  python aggregate_subjects.py --output-dir {output_dir}")


WEIGHTS_SHA256 = Path(__file__).resolve().parents[3] / "frozen" / "weights.sha256"


def check_weights(cfg) -> None:
    """Refuse to run on model weights that differ from the released ones."""
    import hashlib
    expected = {}
    for line in WEIGHTS_SHA256.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            expected[name.lstrip("*")] = digest
    for name, m in cfg.models.items():
        path = Path(m["trained_model_path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected.get(path.name) != digest:
            raise RuntimeError(f"{path} does not match the released weights "
                               f"(frozen/weights.sha256)")


def main():
    parser = argparse.ArgumentParser(
        description="Feature extraction: raw wrist recordings -> per-recording "
                    "bout, window, daily activity, sleep and RAR files")
    parser.add_argument("--input", required=True,
                        help="folder searched recursively for .cwa(.gz), .bin(.gz), .mat")
    parser.add_argument("--output", required=True,
                        help="features folder; recordings go to axivity/ and geneactive/")
    parser.add_argument("--device", default=None, choices=["Axivity", "GENEActive"],
                        help="device of .mat files (.cwa and .bin are detected)")
    parser.add_argument("--weights", required=True, help="folder with the ElderNet .pt files")
    parser.add_argument("--stages", nargs="+", choices=list(ALL_STAGES),
                        default=list(ALL_STAGES))
    parser.add_argument("--config", default=None, help="extraction config (default: bundled)")
    args = parser.parse_args()

    cfg = load_config(args.config, weights_dir=args.weights)
    check_weights(cfg)
    cfg["sensor_device"] = args.device
    cfg["data"] = Config(data_path=args.input, output_path=args.output)
    run_full_pipeline(cfg, stages=set(args.stages))


if __name__ == '__main__':
    main()
