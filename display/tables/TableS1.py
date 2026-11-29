"""Supplementary Table 1: the features of the five gait facets and physical activity.

One row per feature group (a base metric crossed with a family of summary statistics).
The row texts are the manuscript's. The table verifies itself: the columns named by each
measure's rows must equal the feature set the analysis uses (the dlgait.facets lists
behind resolve_facets, and DOMAIN_DEFS), so a taxonomy change breaks this script instead
of leaving a stale table. Citation numbers are omitted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dlgait.clinic.fmt import write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402
from dlgait.facets import (CORE4, DOMAIN_DEFS, DOMAINS, L1_METRICS,  # noqa: E402
                           L2_FAMILIES, L3_METRICS, L4_METRICS)


def l1(m):
    return [f"bout_{m}_{s}" for s in ("median", "p10", "p90")]


# (printed facet, measure name, feature group, columns, definition)
ROWS = [
    ('F1', 'Gait quantity', 'Daily walking time',
     ["daily_walking_median"],
     'Minutes per day spent in detected walking bouts, median across recording days'),
    ('F1', 'Gait quantity', 'Daily step count',
     ["daily_step_count_median"],
     'Steps per day summed over detected bouts, median across recording days'),
    ('F1', 'Gait quantity', 'Walking bouts per day',
     ["daily_n_bouts_median", "daily_n_bouts_gt30s_median", "daily_n_bouts_gt60s_median"],
     'Number of walking bouts per day at three duration thresholds (any bout, longer than 30 s, longer than 60 s), median across recording days; the thresholds separate sustained walking from brief transfers'),
    ('F1', 'Gait quantity', 'Bout duration',
     ["bout_duration_sec_median"],
     'Duration of a walking bout in seconds, median across bouts'),
    ('F1', 'Gait quantity', 'Steps per bout',
     ["bout_total_steps_median"],
     'Steps taken in a walking bout, median across bouts'),
    ('F2', 'Gait bout characteristics', 'Gait speed',
     l1("speed"),
     'Walking speed in m/s, predicted by ElderNet for each 10 s window of a bout. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles, so each metric contributes its typical, low and high end.'),
    ('F2', 'Gait bout characteristics', 'Cadence',
     l1("cadence"),
     'Steps per minute, predicted per 10 s window by the same model. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Stride length',
     l1("gait_length_indirect"),
     'Stride length in m, derived as 120 x speed / cadence rather than predicted directly. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Arm-swing amplitude',
     l1("arm_swing_amplitude"),
     'Amplitude of the wrist acceleration swing in g: median positive minus median negative acceleration peak, peaks separated by at least 0.75 of a step period (Brink-Kjær, A. et al. Preprint at medRxiv https://doi.org/10.1101/2023.08.01.23293509 (2023)). Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Gait regularity (deep learning)',
     l1("regularity_eldernet"),
     'Consistency of the acceleration signal, predicted per 10 s window by the ElderNet regularity model; unitless, higher is more regular. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Gait regularity (autocorrelation)',
     l1("regularity_sp"),
     'Consistency from the autocorrelation of the acceleration magnitude over the whole bout, by signal processing rather than a model; unitless. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Signal entropy',
     l1("entropy"),
     'Sample entropy (m = 2, r = 0.15) of the bout acceleration magnitude; higher means a less predictable, less repetitive signal. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F2', 'Gait bout characteristics', 'Dominant stepping frequency',
     l1("dom_freq"),
     'Frequency in Hz of the largest peak of the bout power spectral density within the gait band. Summarized over all walking bouts of the recording as the median and the 10th and 90th percentiles.'),
    ('F3', 'Within-bout variability', 'Within-bout coefficient of variation',
     [f"l3cv_{m}" for m in L3_METRICS],
     "How much a metric fluctuates inside a single walk: the standard deviation across the 10 s windows of a bout, taken as the median over bouts and divided by that person's median value of the metric, which makes it scale-free and so comparable with the bout-to-bout variability of F4. Computed for gait speed, cadence, stride length and gait regularity (deep learning), and arm-swing amplitude"),
    ('F4', 'Bout-to-bout variability', 'Bout-to-bout coefficient of variation',
     [f"bout_{m}_cv" for m in L4_METRICS],
     'How much walking differs from one walk to the next: the standard deviation across all bouts of the recording divided by their mean. Computed for the eight bout metrics of F2 plus bout duration and steps per bout'),
    ('F5', 'Distribution shape and day-to-day variability', 'Multimodality (Hartigan dip statistic)',
     [f"dist_{m}_dip_stat" for m in CORE4],
     'Departure of the bout distribution from a single mode; a high value means walking splits into separate slow and fast modes rather than varying around one typical value. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('F5', 'Distribution shape and day-to-day variability', 'Distribution entropy',
     [f"dist_{m}_shannon_entropy" for m in CORE4],
     'Shannon entropy of the bout distribution; how evenly the person spreads across their own range rather than concentrating in part of it. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('F5', 'Distribution shape and day-to-day variability', 'Distance from a Gaussian',
     [f"dist_{m}_wasserstein_to_normal" for m in CORE4],
     'Wasserstein distance between the bout distribution and a normal distribution of the same mean and standard deviation. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('F5', 'Distribution shape and day-to-day variability', 'Day-to-day distribution stability',
     [f"stability_{m}_mean_wasserstein" for m in CORE4],
     'Mean Wasserstein distance between the distributions of each pair of recording days; a high value means the whole distribution, not just its average, shifts from one day to the next. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('F5', 'Distribution shape and day-to-day variability', 'L-skewness',
     [f"bout_{m}_l_skewness" for m in CORE4],
     'Asymmetry of the bout distribution, as an L-moment rather than the ordinary third moment so that a few unusual bouts cannot dominate it. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('F5', 'Distribution shape and day-to-day variability', 'L-kurtosis',
     [f"bout_{m}_l_kurtosis" for m in CORE4],
     'Tailedness of the bout distribution, as an L-moment; high values mean the extremes sit far from the bulk of the walking. Computed for each of the four core metrics (gait speed, cadence, stride length and gait regularity (deep learning))'),
    ('PA', 'Physical activity', 'Total daily physical activity',
     list(DOMAIN_DEFS["PA"]["cols"]),
     'Sum over a day of the 15 s epoch sums of Euclidean Norm Minus One (ENMO) in g, i.e. the total quantity of wrist movement whether or not it is walking, summarized across recording days by four facet statistics (median, mean, 10th and 90th percentiles).'),
]
BLOCK = {"F1": "L2", "F2": "L1", "F3": "L3", "F4": "L4", "F5": "L5", "PA": "PA"}


def canonical():
    """Feature set of each measure as the analysis defines it."""
    l5 = []
    for m in CORE4:
        l5 += [f"dist_{m}_dip_stat", f"dist_{m}_shannon_entropy",
               f"dist_{m}_wasserstein_to_normal", f"stability_{m}_mean_wasserstein"]
    l5 += [f"bout_{m}_{k}" for m in CORE4 for k in ("l_skewness", "l_kurtosis")]
    sets = {"L1": [c for m in L1_METRICS for c in l1(m)],
            "L2": [f"{fam}_median" for fam in L2_FAMILIES],
            "L3": [f"l3cv_{m}" for m in L3_METRICS],
            "L4": [f"bout_{m}_cv" for m in L4_METRICS], "L5": l5}
    sets.update({k: list(DOMAIN_DEFS[k]["cols"]) for k in DOMAINS})
    return {k: set(v) for k, v in sets.items()}


def verify():
    problems = []
    for block, expected in canonical().items():
        got = [c for r in ROWS if BLOCK[r[0]] == block for c in r[3]]
        if len(got) != len(set(got)) or set(got) != expected:
            problems.append(f"{block}: missing {sorted(expected - set(got))}, "
                            f"extra {sorted(set(got) - expected)}")
    if problems:
        raise RuntimeError("feature dictionary is out of date: " + "; ".join(problems))


def main(paths=None):
    paths = paths or load_paths()
    verify()
    rows = [["Facet", "Measure name", "Feature group", "n features", "Definition"]]
    rows += [[blk, name, grp, str(len(cols)), d] for blk, name, grp, cols, d in ROWS]
    write_table(rows, paths.tables / "TableS1.csv")


if __name__ == "__main__":
    main()
