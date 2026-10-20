"""Freeze the MAP baseline PC1 loadings that orient the NHANES facet scores, so the
NHANES analyses run without the MAP table. Writes frozen/map_pc1_loadings.json
(aggregate loadings and PC1 shares only; no participant data).

    python -m analyses.nhanes_map_loadings
"""
from __future__ import annotations

import json
import warnings

from dlgait.cohorts.nhanes import FROZEN_MAP_LOADINGS, map_facet_loadings_from_data
from dlgait.config import load_paths


def main(paths=None):
    warnings.simplefilter("ignore")
    load, var = map_facet_loadings_from_data(paths or load_paths())
    payload = {"description": "MAP baseline (n = 1,023) PC1 loadings per facet and for "
                              "the union of facet features (MI); sign oriented to the "
                              "in-clinic 8-ft gait speed.",
               "pc1_var": var, "loadings": load}
    FROZEN_MAP_LOADINGS.parent.mkdir(exist_ok=True)
    FROZEN_MAP_LOADINGS.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[out] {FROZEN_MAP_LOADINGS}")


if __name__ == "__main__":
    main()
