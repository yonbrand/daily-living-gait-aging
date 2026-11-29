# Multifaceted daily-living gait: replication code

Code for *Multifaceted Daily-Living Gait Reveals Age-Related Differences by Midlife and
Predicts Adverse Health Outcomes*. It reproduces every figure, table and quoted number of
the manuscript, from raw wrist accelerometry to the display items, for two cohorts:

- **Rush Memory and Aging Project (MAP):** 1,023 older adults, 2,523 multi-day wrist
  recordings. Data are available to qualified investigators from the
  [RADC Research Resource Sharing Hub](https://www.radc.rush.edu) under a data use agreement.
- **NHANES 2011-2014:** open data from the
  [National Center for Health Statistics](https://www.cdc.gov/nchs/nhanes): raw 80 Hz
  wrist accelerometry, demographics and the linked mortality file.

No participant data are included in this repository.

## What the analysis does

Walking bouts are detected in each multi-day wrist recording with ElderNet, a
self-supervised deep-learning model for wrist-based gait analysis in older adults, which
also estimates per-window speed, cadence, stride length and regularity. Seventy gait
metrics are grouped a priori into five facets:

| Facet | Code key | Content |
|---|---|---|
| F1 typical performance | L1 | median, P10 and P90 of eight bout metrics |
| F2 gait quantity | L2 | daily walking time, steps and bout counts |
| F3 within-bout variability | L3 | within-bout SD relative to the bout median |
| F4 bout-to-bout variability | L4 | across-bout coefficient of variation |
| F5 distributional structure and stability | L5 | distribution shape and day-to-day stability |

Each facet is scored as the first principal component of its metrics (loadings fit on
each participant's first recording). The Daily-Living Gait Index (DLGI) is the
PC1-loading-weighted mean of the five facet scores. Physical activity, sleep and the
circadian rest-activity rhythm are scored the same way, and the Global Sensor Index
combines all eight measures. The code keys L1-L5 and "MI" (the DLGI) are the internal
names used throughout the code and results files.

## Installation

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
[GitHub release](../../releases) of this repository; put them in the folder named by
`weights_dir` in `config/paths.yaml`. Extraction checks them against
`frozen/weights.sha256` and stops on a mismatch. Everything after extraction runs on a CPU.

## Running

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

Steps whose inputs are absent are skipped with a message. The full run takes several
hours, dominated by the bootstrap analyses (see the table below).

### 3. Verification

`tests/verify.py` compares each regenerated table, cell by cell, with the printed
manuscript table (`tests/expected/tables/`, extracted from the manuscript) and reports
every difference. Places where the published manuscript and this code differ, and why,
are listed in [KNOWN_DIFFERENCES.md](KNOWN_DIFFERENCES.md).

## Display items

| Item | Analysis (`analyses/`) | Display module | Data | Run time |
|---|---|---|---|---|
| Figure 1 | `within_person`, `nhanes_structure` + one raw recording (config key `map.fig1_recording`) | `display/figures/Fig1.py` | MAP, NHANES | ~2 min |
| Figure 2 | `within_person` | `display/figures/Fig2.py` | MAP | ~30 min (shared) |
| Figure 3, Supp. Table 7 | `fig3_nested` | `display/figures/Fig3.py` | MAP | several hours |
| Figure 4 | `nhanes_decline_onset` | `display/figures/Fig4.py` | NHANES | 1-3 h |
| Table 1 | `table1_characteristics` | `display/tables/Table1.py` | MAP, NHANES | <1 min |
| Table 2, Supp. Table 5 | `map_mortality`, `map_incident` | `display/tables/Table2.py` | MAP | ~50 min |
| Table 3 | `nhanes_mortality` | `display/tables/Table3.py` | NHANES | minutes |
| Extended Data Fig. 1 | `participant_flow` | `display/figures/ExtDataFig1.py` | MAP | <1 min |
| Extended Data Fig. 2 | `within_person` | `display/figures/ExtDataFig2.py` | MAP, NHANES | shared |
| Extended Data Fig. 3 | `within_person` | `display/figures/ExtDataFig3.py` | MAP, NHANES | shared |
| Extended Data Fig. 4 | `within_person` | `display/figures/ExtDataFig4.py` | MAP | shared |
| Supp. Fig. 1 | `within_person` | `display/figures/FigS1.py` | MAP | shared |
| Supp. Fig. 2 | `within_person` | `display/figures/FigS2.py` | NHANES | shared |
| Extended Data Fig. 5 | `within_person` | `display/figures/ExtDataFig5.py` | MAP, NHANES | shared |
| Extended Data Fig. 6, Supp. Table 12 | `supermovers` | `ExtDataFig6.py`, `TableS12.py` | MAP | minutes |
| Supp. Table 1 | (feature lists) | `display/tables/TableS1.py` | MAP | <1 min |
| Supp. Table 2 | `nhanes_structure` | `display/tables/TableS2.py` | MAP, NHANES | minutes |
| Extended Data Table 1 and Supp. Tables 3 and 14 | `within_person` | `ExtDataTable1.py`, `TableS3.py`, `TableS14.py` | MAP | shared |
| Supp. Table 4 | `map_mortality`, `map_incident`, `nhanes_mortality` | `TableS4.py` | MAP, NHANES | shared |
| Supp. Tables 6 and 7 | `clinic_comparison` | `TableS6.py`, `TableS7.py` | MAP | minutes |
| Extended Data Table 2 | `clinical_utility` | `ExtDataTable2.py` | MAP | ~25 min |
| Supp. Table 8 | `full_feature_benchmark` | `TableS8.py` | MAP | ~4 h |
| Results: DLGI vs clinic decline, r | `clinic_bivariate` (R) | (text only) | MAP | ~2 h (11 workers) |
| Methods: breakpoints without adults under 40 | `nhanes_onset_age40` | (text only) | NHANES | ~30 min |
| Supp. Table 9 | `incremental_ladder` | `TableS9.py` | MAP | ~15 min |
| Extended Data Table 3 and Supp. Table 10 | `nhanes_decline_onset`, `nhanes_breakpoint_sex`, `nhanes_breakpoint_diff` | `ExtDataTable3.py`, `TableS10.py` | NHANES | 1-3 h each |
| Supp. Table 11 | `nhanes_mortality` | `TableS11.py` | NHANES | shared |
| Supp. Table 13 | `multipc_sensitivity` | `TableS13.py` | MAP | ~25 min |
| Supp. Table 15 | `map_incident` (both onset rules) | `TableS15.py` | MAP | shared |
| Supp. Table 16 | `ph_timesplit` | `TableS16.py` | MAP | ~3 min |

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

See [CITATION.cff](CITATION.cff). Released under the [MIT license](LICENSE).
