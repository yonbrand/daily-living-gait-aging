# Data

No participant data are distributed with this repository. This file describes where the
data come from, which files the code expects, and how the per-recording features are
built from the raw recordings. All locations are set in `config/paths.yaml` (copy
`config/paths.example.yaml`).

## Rush Memory and Aging Project (MAP)

**Access.** Wrist recordings and clinical data are available to qualified investigators
from the [RADC Research Resource Sharing Hub](https://www.radc.rush.edu) under a data use
agreement. Request the MAP wrist accelerometry (Axivity AX3 and GENEActive) and the
visit-level and participant-level clinical files.

**Files** (`map:` block of the config):

| Key | Content |
|---|---|
| `raw_dir` | raw wrist recordings, one file per recording identified by participant ID and follow-up year (`.cwa`, `.bin` or `.mat`, optionally gzipped) |
| `radc_long` | RADC visit-level file, release of 2026-06-10 (one row per participant and follow-up year) |
| `radc_cross` | RADC participant-level file, release of 2026-06-10 (one row per participant) |
| `radc_long_followup` | RADC visit-level file, release of 2026-08-04, used for vital status and censoring |
| `features_dir` | output of step 1 below |
| `visits`, `recording_season` | output of step 3 below; the inputs of every MAP analysis |

### Building the MAP analysis table

**1. Gait, activity and sleep features** (GPU; about 6.5 min per recording). Run once per
device, each into its own folder under `features_dir`:

```bash
python -m dlgait.extraction.run_pipeline --input <Axivity recordings> \
    --output <features_dir>/axivity --device Axivity --weights <weights_dir>
python -m dlgait.extraction.run_pipeline --input <GENEActive recordings> \
    --output <features_dir>/geneactive --device GENEActive --weights <weights_dir>
```

Each recording is resampled to 30 Hz, walking bouts are detected and characterized with
ElderNet, and the run writes per-recording `bouts/`, `windows/`, `daily_pa/`,
`daily_sleep/` and `rar/` files. Runs are resumable: finished recordings are skipped. The
model weights are checked against `frozen/weights.sha256` before anything runs.

**2. Circadian rest-activity rhythm** (CPU). MIMS units are computed at each recording's
native sampling rate, separately from step 1:

```bash
python -m dlgait.circadian.run_circadian --raw-root <raw_dir> --out-dir <features_dir>/circadian
```

This writes `circadian_rar.csv` (one row per recording) and `circadian_failures.csv`.

**3. Analysis table.** Aggregates every recording, merges the RADC files and the
circadian metrics, and derives the outcomes:

```bash
python -m dlgait.cohorts.build_map --features <features_dir> \
    --circadian <features_dir>/circadian/circadian_rar.csv \
    --radc-long <radc_long> --radc-cross <radc_cross> --out <folder of visits>
```

The output is `map_visits.csv`, with one row per recording that has an RADC visit (2,523
recordings of 1,023 participants in the manuscript), and `recording_season.csv`. Point
`visits` and `recording_season` in the config at them.

Recordings of the 2024 recruitment batch were extracted into a separate folder
(`axivity_2024new`) and are folded into the Axivity device by step 3. See
[KNOWN_DIFFERENCES.md](KNOWN_DIFFERENCES.md) for the recordings that were originally
extracted from `.mat` exports.

## NHANES 2011-2014

**Access.** Open data from the
[National Center for Health Statistics](https://www.cdc.gov/nchs/nhanes): the raw 80 Hz
wrist accelerometry of cycles G (2011-2012) and H (2013-2014), the demographic and
examination files, and the public-use linked mortality file.

**Files** (`nhanes:` block of the config):

| Key | Content |
|---|---|
| `dir` | downloads and extraction output |
| `summary` | per-participant gait and activity features |
| `labels` | demographics, survey design variables and covariates |
| `mortality` | linked mortality status and follow-up time |

### Building the NHANES tables

Below, `<dir>` is `nhanes.dir` from the config. Steps 1-4 take seconds to minutes;
step 5 needs a GPU (about 6 min per participant) and can be split over workers.

```bash
C=<dir>/_cache; D=<dir>; F=<dir>/features
# 1. Download every NCHS/CDC file (checksums written to $C/manifest.json)
python -m dlgait.cohorts.nhanes_build.download --cache-dir $C
# 2. Cohort: aged 20+ with valid wrist accelerometry (9,504 participants)
python -m dlgait.cohorts.nhanes_build.cohort --cache-dir $C --out-dir $D
# 3. Demographics, survey design and covariates
python -m dlgait.cohorts.nhanes_build.labels --cache-dir $C --out $D/nhanes_labels.csv
# 4. Linked mortality
python -m dlgait.cohorts.nhanes_build.mortality --cache-dir $C --out $D/nhanes_mortality.csv
# 5. Raw 80 Hz recordings -> gait, activity and sleep features; worker i of n
python -m dlgait.cohorts.nhanes_build.extract --cohort-csv $D/cohort_demographics.csv     --out-dir $F --work-dir <scratch folder of worker i> --shard i/n
# 6. Per-participant aggregate (subject_features.csv)
python -m dlgait.cohorts.nhanes_build.build --features $F --out-dir $D
# 7. Circadian rest-activity rhythm from the NCHS minute-level MIMS files
python -m dlgait.cohorts.nhanes_build.circadian --summary $D/subject_features.csv     --labels $D/nhanes_labels.csv --cache-dir $C --out $D/nhanes_circadian_rar.csv
# 8. Final table with the circadian metrics (subject_summary_full.csv)
python -m dlgait.cohorts.nhanes_build.build --features $F --out-dir $D     --circadian $D/nhanes_circadian_rar.csv
```

Step 5 is resumable, and each worker marks its share finished with
`$F/_DONE_shard_i_of_n`. Step 7 uses wear days from step 6, which is why `build` runs
twice. Point `summary`, `labels` and `mortality` in the config at the outputs of steps 8,
3 and 4.
