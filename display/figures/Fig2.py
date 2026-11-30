"""Fig. 2 (five facets and the DLGI): within-person aging in MAP. Reads
results/within_person/slopes.csv."""
from __future__ import annotations

from dlgait.config import load_paths
from display.figures import _spaghetti as S

PANELS = ["L2", "L1", "L3", "L4", "L5", "MI"]   # drawn order: gait quantity is F1


def main(paths=None):
    paths = paths or load_paths()
    slopes = S.slope_dict(paths.results / "within_person" / "slopes.csv")
    df = S.common_frame(paths)
    for slot, keys in (("Fig2", PANELS),):
        S.draw(df, {k: f"pc_{k}" for k in keys}, slopes,
               paths.figures / f"{slot}.png")


if __name__ == "__main__":
    main()
