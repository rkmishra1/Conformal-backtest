"""Shared matplotlib style for all figures (Okabe-Ito palette, print-friendly)."""
import matplotlib as mpl

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7",
      "grey": "#7F7F7F"}

COL = {"kupiec": OI["blue"], "christ_cc": OI["sky"], "as2": OI["green"],
       "mon_block": OI["orange"], "mon_block_ratio": OI["red"], "ep_ratio": OI["purple"],
       "ep_full": OI["grey"]}
MARK = {"kupiec": "o", "christ_cc": "s", "as2": "^", "mon_block": "D",
        "mon_block_ratio": "v", "ep_ratio": "P", "ep_full": "x"}
LS = {"kupiec": "-", "christ_cc": "--", "as2": "-.", "mon_block": "-",
      "mon_block_ratio": "-", "ep_ratio": "--", "ep_full": ":"}

RAW = OI["red"]
ADJ = OI["blue"]
ALT = OI["green"]
STRESS_SHADE = "0.88"


def apply():
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9,
        "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "lines.markersize": 3.8, "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    })
