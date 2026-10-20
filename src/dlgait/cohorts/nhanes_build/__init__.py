"""NHANES 2011-2014: public CDC files -> the analysis inputs of dlgait.cohorts.nhanes.

Steps, each a command (`python -m dlgait.cohorts.nhanes_build.<step> --help`):

  download   demographic/questionnaire XPT files, linked mortality files and the
             PhysioNet minute-level MIMS grids into a cache folder
  cohort     participants aged 20+ with valid raw accelerometry (PAXSTS == 1)
  labels     age, sex, education and the other per-participant labels
  mortality  linked mortality: event and years from the exam
  extract    per participant: raw 80 Hz archive -> dlgait.extraction outputs
  build      aggregate the extraction outputs to one row per participant
  circadian  rest-activity metrics from CDC's minute MIMS (needs the aggregate)
  build      again, now with --circadian: the final subject summary

Outputs are participant-level and are written outside the repository.
"""

CYCLES = {
    "2011-2012": {"year": "2011", "suffix": "G", "pax": "pax_g"},
    "2013-2014": {"year": "2013", "suffix": "H", "pax": "pax_h"},
}
MIN_AGE = 20            # analysis cohort: adults aged 20+
