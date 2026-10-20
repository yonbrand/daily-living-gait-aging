"""Column names shared by every analysis."""

ID_COL = "projid"            # MAP participant id (NHANES: seqn, renamed on load)
AGE_COL = "age_at_visit"     # age at the recording
DEVICE_COL = "device"        # wrist accelerometer: geneactive / axivity
WEAR_COL = "wear_days"       # valid days in the recording
CLINIC_REF = "gait_speed"    # in-clinic 8-ft walk speed
COVARS = ["msex", "educ"]
SEASON_COLS = ["season_sin1", "season_cos1", "season_sin2", "season_cos2"]
