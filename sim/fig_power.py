"""Power curves against break magnitude, rejection rates at the 5% nominal level.

Volatility breaks x{1, 1.1, 1.25, 1.5, 2, 3} with GARCH-N data, and tail thickening from
t(5) to t(4, 3.5, 3, 2.5) with GARCH-t data, GARCH-N forecast model in both panels,
400 replications per point. Writes power_curves.json and ../fig_power_curves.pdf.
"""
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from sim import BASE, run_one
import plotstyle

REPS = 400
POINTS_VOL = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
POINTS_DF = [5.0, 4.0, 3.5, 3.0, 2.5]
TESTS = ["kupiec", "christ_cc", "as2", "mon_block", "mon_block_ratio", "ep_ratio"]
LABELS = {"kupiec": "Kupiec", "christ_cc": "Christoffersen CC", "as2": "Acerbi-Székely Z2",
          "mon_block": "Tail-count monitor, additive", "mon_block_ratio": "Tail-count monitor, ratio",
          "ep_ratio": "Test martingale, ratio"}


def point_cfg(panel, v):
    if panel == "vol":
        cfg = dict(BASE, nu_data=None, model="garchn", label=f"vol{v}")
        if v != 1.0:
            cfg["break_vol"] = v
    else:
        cfg = dict(BASE, nu_data=5, model="garchn", label=f"df{v}")
        if v != 5.0:
            cfg["break_nu"] = v
    return cfg


def job(args):
    panel, v, i = args
    cfg = point_cfg(panel, v)
    r = run_one((cfg, 50_000 + 31 * i + zlib.crc32(cfg["label"].encode()) % 997))
    return panel, v, {t: r[t] for t in TESTS}


if __name__ == "__main__":
    t0 = time.time()
    jobs = [("vol", v, i) for v in POINTS_VOL for i in range(REPS)] + \
           [("df", v, i) for v in POINTS_DF for i in range(REPS)]
    acc = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for panel, v, r in ex.map(job, jobs, chunksize=20):
            for t in TESTS:
                acc.setdefault((panel, v, t), []).append(r[t])
    out = {"vol": {}, "df": {}}
    for (panel, v, t), vals in acc.items():
        out[panel].setdefault(str(v), {})[t] = float(np.nanmean(vals))
    json.dump(out, open("power_curves.json", "w"), indent=1)
    print(f"elapsed {time.time() - t0:.0f}s")

    plotstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, (panel, xs, xlabel) in zip(axes, [
            ("vol", POINTS_VOL, "Volatility multiplier after the break"),
            ("df", POINTS_DF, "Student-t degrees of freedom after the break")]):
        for t in TESTS:
            ys = [100 * out[panel][str(x)][t] for x in xs]
            ax.plot(xs, ys, marker=plotstyle.MARK[t], color=plotstyle.COL[t],
                    ls=plotstyle.LS[t], label=LABELS[t])
        ax.axhline(5, color="0.3", ls=":", lw=0.9)
        ax.set_xlabel(xlabel)
        if panel == "df":
            ax.invert_xaxis()
    axes[0].set_ylabel("Rejection rate (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("(a) Volatility break", loc="left")
    axes[1].set_title("(b) Tail thickening", loc="left")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("../fig_power_curves.pdf")
    print("fig_power_curves.pdf saved")
