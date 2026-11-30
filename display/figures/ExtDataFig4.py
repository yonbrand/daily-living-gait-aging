"""Extended Data Fig. 4: within-person aging of each measure's fastest-declining
metric in MAP. Reads results/within_person/exemplar_slopes.csv."""
from __future__ import annotations

from dlgait import within_person as W
from dlgait.config import load_paths
from display.figures import _spaghetti as S

# drawn order (rush LEVEL_ORDER_S4, gait_pa): gait quantity first, PA, then the DLGI
PANELS = ["L2", "L1", "L3", "L4", "L5", "PA", "MI"]


def main(paths=None):
    paths = paths or load_paths()
    slopes = S.slope_dict(paths.results / "within_person" / "exemplar_slopes.csv")
    df = S.common_frame(paths)
    panels = {}
    for k in PANELS:
        feat, sign = slopes[k]["feature"], int(slopes[k]["sign"])
        if k in ("MI", "GSI"):
            panels[k] = feat
        else:
            df[f"__or_{feat}"] = sign * df[feat]
            panels[k] = f"__or_{feat}"
    S.draw(df, panels, slopes, paths.figures / "ExtDataFig4.png",
           subtitles={k: W.EXEMPLARS[k][1] for k in panels}, exemplar=True)


if __name__ == "__main__":
    main()
