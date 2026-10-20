"""MIMS-unit (Monitor Independent Movement Summary) in Python.

A port of mHealthGroup/MIMSunit (R, CRAN 0.11.3), the reference implementation for
John D, Tang Q, Albinali F, Intille S. "An Open-Source Monitor-Independent Movement
Summary for Accelerometer Data Processing." J Meas Phys Behav 2019.

Why port rather than call the R package. MIMSunit takes a data frame of timestamp +
x/y/z at RAW resolution, so driving it from our pipeline would mean marshalling 60-86
million rows per recording across the R boundary, 2,759 times. It also needs R >= 4
plus eleven versioned dependencies, where this machine has R 3.6.1 with 17 packages.
A port folds into the decode/calibrate path we already own.

The port is validated against ground truth rather than trusted: CDC publishes official
minute-level MIMS (PAXMTSM) for every NHANES participant, and we hold the raw 80 Hz
signal for 53 of them, so the same subjects can be compared minute by minute. See
external_validation/nhanes/mims_python_validate.py.

Pipeline, mirroring custom_mims_unit() with mims_unit()'s defaults:

  1. interpolate to 100 Hz               interpolate_signal(sr=100, "spline_natural")
  2. Butterworth bandpass 0.2-5 Hz, order 4, applied CAUSALLY
  3. rectify, then trapezoidal AUC per epoch per axis, in g-seconds
  4. deadband: 0 < v <= 1e-4 * samples_per_epoch  ->  0
  5. MIMS = X + Y + Z

Three details that are easy to get wrong and are deliberate here:

  * R's `signal::filter(b, a, x)` is a ONE-DIRECTIONAL IIR filter, so the equivalent is
    scipy.signal.lfilter, NOT filtfilt. Using filtfilt would zero the phase distortion
    and change every value.
  * The deadband in step 4 scales with epoch length (1e-4 * n_samples, so 0.6 for a
    1-minute epoch at 100 Hz). This is what gives MIMS a true zero at rest, and is
    precisely the property our rectified ENMO lacks: ENMO clips the negative half of
    sensor noise and so reads strictly positive when nobody is moving.
  * The reference requires >= 90% of the expected samples in an epoch before
    integrating; short epochs return the missing marker rather than a partial AUC.

Not ported: the `extrapolate()` stage, which reconstructs samples that saturate the
device dynamic range using local spline regression (noise_level 0.03, k 0.05,
spar 0.6). It matters for high-intensity activity in devices with a narrow range;
wrist recordings in older adults rarely saturate. `use_extrapolation=False` is
therefore the default here and the validation measures what that costs, but a
recording with real saturation will read LOW.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, lfilter

MIMS_SR = 100.0            # reference resamples everything to 100 Hz
MIMS_CUTOFFS = (0.2, 5.0)
MIMS_ORDER = 4
DEADBAND_PER_SAMPLE = 1e-4  # threshold = this * samples_per_epoch
# mims_unit()'s default epoch. Integration and the deadband are applied at THIS
# resolution and the results summed to the requested output epoch, because the
# deadband threshold scales with epoch length and so is not invariant to when it is
# applied. See the note at the deadband for the measured difference.
BASE_EPOCH_SEC = 5.0
MISSING = -0.01             # reference emits -0.01 for unusable epochs
ABNORMAL_INPUT = -150.0     # inputs below this are missing markers, not acceleration
MIN_EPOCH_COVERAGE = 0.9


def _resample_100hz(t_sec, xyz, t_start, t_stop):
    """Natural cubic spline onto a uniform 100 Hz grid spanning [t_start, t_stop).

    The grid is supplied by the caller rather than taken from the data so that epoch
    boundaries can be anchored to the wall clock; deriving it from t_sec[0] would
    shift the whole grid whenever a recording opens with dropped samples."""
    t_out = np.arange(t_start, t_stop, 1.0 / MIMS_SR)
    out = np.empty((len(t_out), xyz.shape[1]))
    for j in range(xyz.shape[1]):
        out[:, j] = CubicSpline(t_sec, xyz[:, j], bc_type="natural")(t_out)
    return t_out, out


def compute_mims(xyz, fs, epoch_sec=60.0, t_sec=None, per_axis=False,
                 anchor_epochs=True, base_epoch_sec=BASE_EPOCH_SEC, truncate=False):
    """MIMS-unit per epoch from calibrated triaxial acceleration in g.

    Args:
        xyz: (N, 3) calibrated acceleration, g.
        fs: native sampling rate, Hz.
        epoch_sec: output epoch. CDC's PAXMTSM is 1 minute.
        t_sec: optional (N,) sample times in SECONDS. Defaults to a uniform grid at
            `fs` starting at 0. To align epochs to the wall clock, pass absolute
            seconds (e.g. Unix time), since the grid is floored onto this scale.
        per_axis: also return the three per-axis AUCs.
        anchor_epochs: floor the first epoch to a multiple of `epoch_sec` on the
            `t_sec` scale, mirroring the reference's segment_data(), which floors to
            wall-clock boundaries. Without this, a recording starting mid-minute
            smears every epoch across two clock minutes.

    Returns:
        (values, t0) or (values, t0, per_axis). `values` is one MIMS number per epoch
        with MISSING (-0.01) where the epoch was under-covered; `t0` is the start of
        the first epoch on the `t_sec` scale, which the caller needs to place the
        series in time.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must be (N, 3), got {xyz.shape}")
    if t_sec is None:
        t_sec = np.arange(len(xyz)) / float(fs)
    t_sec = np.asarray(t_sec, dtype=float)
    if len(t_sec) != len(xyz):
        raise ValueError("t_sec and xyz must have the same length")

    def _empty(n):
        v = np.full(max(1, n), MISSING)
        return (v, float(t_sec[0]), np.full((len(v), 3), MISSING)) if per_axis \
            else (v, float(t_sec[0]))

    # Missing markers must not be splined as if they were acceleration. The reference
    # likewise splits them out and filters only the remainder as one block, so gaps
    # ARE bridged by design; the coverage test below is what rejects those epochs.
    abnormal = (xyz <= ABNORMAL_INPUT).any(axis=1) | ~np.isfinite(xyz).all(axis=1)
    n_span = int(np.floor((t_sec[-1] - t_sec[0]) / epoch_sec))
    if abnormal.all():
        return _empty(n_span)
    t_ok, xyz_ok = t_sec[~abnormal], xyz[~abnormal]

    # CubicSpline requires >=2 strictly increasing points; batch runs must not die
    # on one malformed recording.
    keep = np.concatenate([[True], np.diff(t_ok) > 0])
    t_ok, xyz_ok = t_ok[keep], xyz_ok[keep]
    if len(t_ok) < 4 or not np.isfinite(t_ok).all():
        return _empty(n_span)

    t0 = (np.floor(t_ok[0] / epoch_sec) * epoch_sec) if anchor_epochs else t_ok[0]
    n_ep = int(np.floor((t_ok[-1] - t0) / epoch_sec))
    if n_ep < 1:
        return _empty(n_span)
    n_per_ep = int(round(epoch_sec * MIMS_SR))

    # Spline only spans observed time, so clamp the grid into [t_ok[0], t_ok[-1]] and
    # let the coverage test below discard the partly-unobservable leading epoch.
    t100, sig = _resample_100hz(t_ok, xyz_ok, t0, t0 + n_ep * epoch_sec)
    inside = (t100 >= t_ok[0]) & (t100 <= t_ok[-1])
    sig[~inside] = 0.0

    b, a = butter(MIMS_ORDER, [c / (MIMS_SR / 2) for c in MIMS_CUTOFFS], btype="band")
    # Causal, matching R's signal::filter. filtfilt would be wrong here.
    filt = lfilter(b, a, sig, axis=0)

    # Integrate and deadband at BASE_EPOCH_SEC, then sum up to the requested epoch.
    # This is not a detail. mims_unit()'s default epoch is "5 sec" and the deadband
    # scales with epoch length (1e-4 * samples_per_epoch), so applying it once over a
    # whole minute uses a threshold of 0.6 where twelve 5-second applications each use
    # 0.05. The former zeroes roughly twice as many minutes as CDC's PAXMTSM does
    # (measured: 40.7% vs 20.8%), while the latter reproduces it.
    n_base = int(round(base_epoch_sec * MIMS_SR))
    per_out = int(round(epoch_sec / base_epoch_sec))
    if n_per_ep % n_base or per_out < 1:
        raise ValueError(f"epoch_sec={epoch_sec} must be a multiple of "
                         f"{base_epoch_sec}s")
    n_base_ep = n_ep * per_out
    blocks = np.abs(filt[: n_base_ep * n_base]).reshape(n_base_ep, n_base, 3)
    dt = 1.0 / MIMS_SR
    # trapezoid: dt * (sum of all points - half of each endpoint), identical to
    # sum_i dt*(y_i + y_{i-1})/2
    base_auc = dt * (blocks.sum(axis=1)
                     - 0.5 * (blocks[:, 0, :] + blocks[:, -1, :]))

    # `truncate` defaults OFF, a deliberate deviation from the R default, measured
    # against CDC's PAXMTSM on 6 subjects (means over ~60k minutes each):
    #     5s truncate   r 0.9999  median 2.779  zeros 0.368  zero-agree 0.705
    #     1s truncate   r 0.9999  median 2.772  zeros 0.337  zero-agree 0.736
    #     no truncate   r 1.0000  median 3.079  zeros 0.000  zero-agree 0.928
    # CDC's median is 3.081. With truncation we run 10% low and the entire shortfall
    # sits in the quietest minutes, which is precisely the L5 window this port exists
    # to get right. The likely reason is the un-ported extrapolate() stage: it nudges
    # low-level values up, so CDC's clear the threshold where ours fall just under.
    # Reproducing CDC's OUTPUT is the goal here, not its source listing.
    if truncate:
        thr = DEADBAND_PER_SAMPLE * n_base
        base_auc[(base_auc > 0) & (base_auc <= thr)] = 0.0
    auc = base_auc.reshape(n_ep, per_out, 3).sum(axis=1)

    # Coverage is measured in NATIVE samples against native expectation, which is
    # stricter than the reference's post-resample count: after splining, every epoch
    # looks fully sampled, so the reference's own 90% test can never fail on gappy
    # input. An epoch that is >=90% covered is kept even if it is the last one,
    # matching aggregate_for_mims rather than discarding partial trailing epochs.
    edges = t0 + np.arange(n_ep + 1) * epoch_sec
    kept = np.histogram(t_ok, bins=edges)[0]
    bad = kept < MIN_EPOCH_COVERAGE * epoch_sec * fs
    auc[bad] = MISSING

    mims = auc.sum(axis=1)
    mims[bad] = MISSING
    return (mims, float(t0), auc) if per_axis else (mims, float(t0))
