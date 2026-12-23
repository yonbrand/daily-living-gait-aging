# Multifaceted daily-living gait: replication code

Code for *Multifaceted Daily-Living Gait Reveals Age-Related Differences by Midlife,
Longitudinal Decline, and Future Health Risks* ([medRxiv preprint](https://doi.org/10.64898/2026.12.07.26369816), posted under an earlier title). It reproduces every figure and table of the manuscript,
and every quoted number except those of one NHANES sensitivity analysis (see
[KNOWN_DIFFERENCES.md](KNOWN_DIFFERENCES.md)), from raw wrist accelerometry to the display
items, for two cohorts:

- **Rush Memory and Aging Project (MAP):** 1,023 older adults, 2,519 multi-day wrist
  recordings. Data are available to qualified investigators from the
  [RADC Research Resource Sharing Hub](https://www.radc.rush.edu) under a data use agreement.
- **NHANES 2011-2014:** open data from the
  [National Center for Health Statistics](https://www.cdc.gov/nchs/nhanes): raw 80 Hz
  wrist accelerometry, demographics and the linked mortality file.

No participant data are included in this repository.

## What the analysis does

![Analysis pipeline: from a day of wrist accelerometry to gait bouts, the five gait facets and the Daily-Living Gait Index](docs/pipeline.png)

*Figure 1 of the manuscript: the analysis pipeline.*

Walking bouts are detected in each multi-day wrist recording with ElderNet, a
self-supervised deep-learning model for wrist-based gait analysis in older adults, which
also estimates per-window speed, cadence, stride length and regularity. Seventy gait
metrics are grouped a priori into five facets:

| Facet | Code key | Content |
|---|---|---|
| F1 gait quantity | L2 | daily walking time, steps and bout counts |
| F2 gait bout characteristics | L1 | median, P10 and P90 of eight bout metrics |
| F3 within-bout variability | L3 | within-bout SD relative to the bout median |
| F4 bout-to-bout variability | L4 | across-bout coefficient of variation |
| F5 distribution shape and day-to-day variability | L5 | distribution shape and day-to-day stability |

Each facet is scored as the first principal component of its metrics (loadings fit on
each participant's first recording). The Daily-Living Gait Index (DLGI) is the
PC1-loading-weighted mean of the five facet scores. Total daily physical activity, the
comparator measure, is scored the same way. Every common sample is defined on these
reported measures (five facets, DLGI, physical activity). Sleep and rest-activity-rhythm
features are still produced by the extraction step but are not scored or analysed. The
code keys L1-L5 and "MI" (the DLGI) are the internal names used throughout the code and
results files; the printed facet numbers follow the manuscript (F1 = L2, F2 = L1).

## Installation

**Tested on** Windows 10 Enterprise (build 19045) with Python 3.10.13 and the pinned
package versions of `environment.yml` (numpy 1.26.4, pandas 2.3.2, scikit-learn 1.7.2,
statsmodels 0.14.5, lifelines 0.27.8, scikit-survival 0.25.0, xgboost 3.1.2), and R 4.3.3
with nlme 3.1-168 for `clinic_bivariate`. The code is plain Python and R with no
OS-specific calls. Hardware used for the paper: AMD Threadripper (12 cores / 24 threads),
224 GB RAM, NVIDIA RTX A4000 (16 GB) for feature extraction only. No non-standard
hardware is needed after extraction; the analyses run on an ordinary multi-core CPU
(the bootstrap analyses use up to 10 parallel workers by default).

**Install time:** measured at about 2 minutes on the machine above for a new conda
environment with the analysis packages and the repository (51 s for the environment,
80 s for the pinned packages, with a warm package cache), after which `python run.py
demo` passed in a fresh clone. The extraction packages (PyTorch with CUDA and its
dependencies, about 2.5 GB) were not timed; on a typical connection they add an
estimated 5-15 minutes. They are needed only for feature extraction: the analyses and
every display item run without them, except that Figure 1 reads its raw example
recording with `actipy` (from the extraction block; it needs Java). Without `actipy`,
Figure 1 is reported as failed and every other item is still built.

```bash
conda env create -f environment.yml      # Python 3.10, pinned versions used for the paper
conda activate dlgait
cp config/paths.example.yaml config/paths.yaml   # then edit the paths
```

One analysis (`clinic_bivariate`) also needs R >= 4 with the `nlme` package
(see the optional block in `environment.yml`). It calls the `Rscript` named by the
`RSCRIPT` environment variable, else the one on `PATH`.

Feature extraction needs a CUDA GPU (about 6.5 min per recording on an RTX A4000) and the
ElderNet model weights. The six weight files are attached to the
[GitHub release v1.0](https://github.com/yonbrand/daily-living-gait-aging/releases/tag/v1.0) of this repository; put them in the folder named by
`weights_dir` in `config/paths.yaml`. Extraction checks them against
`frozen/weights.sha256` and stops on a mismatch. Everything after extraction runs on a CPU.

## Running

### Demo (no data access needed, under a minute)

```bash
python run.py demo
```

Scores the five gait facets, the DLGI and physical activity for 200 NHANES participants
(`demo/nhanes_demo.csv`, public-use NHANES 2011-2014 rows produced by the extraction
step) with the same functions the analyses use, tabulates each score's Spearman
correlation with age and sex, and checks both outputs byte for byte against
`demo/expected/`. The console output ends with `demo finished in ... s: PASS`; the
scoring takes under a second on a desktop CPU. With 200 participants the estimates
differ from the manuscript's (for example F2 gait bout characteristics r = -0.48 with
age, against -0.49 in the full NHANES sample).

### 1. Feature extraction (raw recordings to per-recording files)

```bash
python -m dlgait.extraction.run_pipeline --input <raw folder> --output <features folder> \
    --weights <weights folder>
```

The device is detected from each file (`.cwa` Axivity, `.bin` GENEActive) and its outputs
go to `axivity/` or `geneactive/` under the features folder. Each recording yields bout, window, daily activity, sleep and rest-activity files. The
aggregation, MAP merge with the RADC files, MIMS circadian metrics and the NHANES
download and extraction steps are described in [DATA.md](DATA.md).

### 2. Analyses and display items

```bash
python run.py all          # analyses -> results/, display items -> output/, then verify
python run.py nhanes       # only the items that need NHANES alone (no RADC access needed)
python run.py analyses --only map_mortality
python run.py display  --only Table2 Fig2
python run.py verify       # compare every table cell with the manuscript
```

Steps whose inputs are absent are skipped with a message. A display item that fails is
reported and skipped, the remaining items are still built, and the command exits non-zero
listing the failed items. The full run takes about 5 hours, dominated by the bootstrap
analyses (see the table below).

### 3. Verification

`tests/verify.py` compares each regenerated table, cell by cell, with the printed
manuscript table (`tests/expected/tables/`, extracted from the manuscript) and reports
every difference. `tests/expected/text_numbers.json` maps every number quoted in the
manuscript text to the results file, column or table cell that produces it. Places where the published manuscript and this code differ, and why,
are listed in [KNOWN_DIFFERENCES.md](KNOWN_DIFFERENCES.md).

## Display items

| Item | Analysis (`analyses/`) | Display module | Data | Run time |
|---|---|---|---|---|
| Figure 1 | `within_person`, `nhanes_structure` + one raw recording (config key `map.fig1_recording`) | `display/figures/Fig1.py` | MAP, NHANES | ~2 min |
| Figure 2 | `within_person` | `display/figures/Fig2.py` | MAP | ~19 min (shared) |
| Figure 3, Supp. Table 7 | `fig3_nested` (and `clinic_comparison` for Supp. Table 7) | `Fig3.py`, `TableS7.py` | MAP | ~7 min (+6 min `clinic_comparison`) |
| Figure 4 | `nhanes_decline_onset` | `display/figures/Fig4.py` | NHANES | ~27 min |
| Table 1 | `table1_characteristics` | `display/tables/Table1.py` | MAP, NHANES | <1 min |
| Table 2 | `map_mortality`, `map_incident` | `display/tables/Table2.py` | MAP | ~20 min |
| Table 3 | `nhanes_mortality` | `display/tables/Table3.py` | NHANES | ~43 min |
| Extended Data Fig. 1 | `participant_flow` | `display/figures/ExtDataFig1.py` | MAP | <1 min |
| Extended Data Fig. 2 | `within_person` | `display/figures/ExtDataFig2.py` | MAP, NHANES | shared |
| Extended Data Fig. 3 | `within_person` | `display/figures/ExtDataFig3.py` | MAP, NHANES | shared |
| Extended Data Fig. 4 | `within_person` | `display/figures/ExtDataFig4.py` | MAP | shared |
| Extended Data Fig. 5 | `within_person` | `display/figures/ExtDataFig5.py` | MAP, NHANES | shared |
| Extended Data Fig. 6, Supp. Table 11 | `supermovers` | `ExtDataFig6.py`, `TableS11.py` | MAP | ~1 min |
| Supp. Fig. 1 | `within_person` | `display/figures/FigS1.py` | MAP | shared |
| Supp. Fig. 2 | `within_person` | `display/figures/FigS2.py` | NHANES | shared |
| Extended Data Table 1, Supp. Tables 4 and 14 | `within_person` | `ExtDataTable1.py`, `TableS4.py`, `TableS14.py` | MAP | shared |
| Extended Data Table 2 | `clinical_utility` | `ExtDataTable2.py` | MAP | ~18 min |
| Extended Data Table 3, Supp. Table 10 | `nhanes_decline_onset`, `nhanes_breakpoint_sex`, `nhanes_breakpoint_diff` | `ExtDataTable3.py`, `TableS10.py` | NHANES | ~27-44 min each |
| Supp. Table 1 | (feature lists) | `display/tables/TableS1.py` | MAP | <1 min |
| Supp. Table 2 | `nhanes_structure` | `display/tables/TableS2.py` | MAP, NHANES | ~13 min |
| Supp. Table 3 | `pct_declining` | `TableS3.py` | MAP | ~3 min |
| Supp. Table 5 | `map_mortality`, `map_incident`, `nhanes_mortality` | `TableS5.py` | MAP, NHANES | shared |
| Supp. Table 6 | `clinic_comparison` | `TableS6.py` | MAP | ~6 min |
| Supp. Table 8 | `full_feature_benchmark` | `TableS8.py` | MAP | ~3.9 h |
| Supp. Table 9 | `incremental_ladder` | `TableS9.py` | MAP | ~6 min |
| Supp. Table 12 | `multipc_sensitivity` | `TableS12.py` | MAP | ~4 min |
| Supp. Table 13 | `pc1_sensitivity` | `TableS13.py` | MAP | ~18 min |
| Supp. Table 15 | `map_incident` (both onset rules) | `TableS15.py` | MAP | shared |
| Supp. Table 16 | `ph_timesplit` | `TableS16.py` | MAP | <1 min |
| Results: DLGI vs clinic decline, r | `clinic_bivariate` (R) | (text only) | MAP | ~47 min (10 workers) |
| Methods: breakpoints without adults under 40 | `nhanes_onset_age40` | (text only) | NHANES | ~13 min |

Run times were measured on the hardware above in a fresh clone and a fresh environment
(30 Nov 2026), with two analyses running at a time: the analyses took 5 h 03 min, of which
`full_feature_benchmark` alone took 3.9 h, and all display items about 2.5 min. A full
`python run.py all` therefore takes about 5 hours.

## Repository layout

```
src/dlgait/      the library: extraction, circadian, cohorts (MAP, NHANES), facets,
                 stats (mixed models), outcomes (Cox), within_person, clinic,
                 supermovers, nhanes_analyses, plotting
analyses/        one module per analysis; writes results/<name>/*.csv
display/         one module per figure or table; writes output/figures, output/tables
frozen/          aggregate constants: MAP PC1 loadings (lets NHANES run without MAP
                 data) and the model-weight checksums
tests/           verify.py and the manuscript reference values
config/          paths.example.yaml
```

All analysis settings (covariates, samples, seeds, bootstrap counts) are fixed in the
code at the values used in the manuscript; there are no hidden switches. Random
procedures are seeded, so a rerun reproduces the same numbers.

## Citation

Brand YE, Oveisgharan S, Buchman AS, Perlman O, Hausdorff JM. Multifaceted daily-living
gait reveals age-related differences during midlife and predicts adverse health outcomes.
*medRxiv* 2026. doi:[10.64898/2026.12.07.26369816](https://doi.org/10.64898/2026.12.07.26369816)

See also [CITATION.cff](CITATION.cff). Released under the [MIT license](LICENSE).
