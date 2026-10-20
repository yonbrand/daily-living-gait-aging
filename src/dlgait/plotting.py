"""Shared figure style, colours and labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DPI = 300

# Paul Tol 'bright' for the facets; grey/black for the indices and the clinic walk.
COLORS = {"L1": "#4477AA", "L2": "#EE6677", "L3": "#228833", "L4": "#CCBB44",
          "L5": "#AA3377", "MI": "#BBBBBB", "GSI": "#666666", "8ft": "#000000",
          "PA": "#009988", "SLEEP": "#EE7733", "CIRC": "#332288"}

LABEL = {"L1": "F1  typical performance", "L2": "F2  gait quantity",
         "L3": "F3  within-bout variability", "L4": "F4  bout-to-bout variability",
         "L5": "F5  higher-order organization", "MI": "DLGI",
         "GSI": "Global Sensor Index", "PA": "Physical activity", "SLEEP": "Sleep",
         "CIRC": "Circadian rest-activity rhythm", "8ft": "Clinic gait speed"}


def pub_style():
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "savefig.dpi": DPI, "figure.dpi": 150,
    })
