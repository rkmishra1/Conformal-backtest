"""All figures of the paper except the power curves (sim/fig_power.py).

Run from the project root:  /usr/bin/python3 figures.py
Needs empirical/emp_*.json and empirical/paths_*.npz (empirical/empirical.py grid ...).
"""
import glob
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import plotstyle as ps
import sim

ps.apply()
STRESS = [("2008-09-01", "2009-03-31"), ("2020-02-20", "2020-04-30"),
          ("2022-01-01", "2022-10-31")]
ASSETS = ["SPX", "STOXX50E", "N225", "USDJPY", "TLT", "BTC"]
ANAME = {"SPX": "S&P 500", "STOXX50E": "EURO STOXX 50", "N225": "Nikkei 225",
         "USDJPY": "USD/JPY", "TLT": "TLT", "BTC": "Bitcoin"}
MODELS = ["HS", "GARCH-t", "QGBM"]


def shade(ax, d):
    for a, b in STRESS:
        m = (d >= np.datetime64(a)) & (d <= np.datetime64(b))
        if m.any():
            ax.axvspan(d[m][0], d[m][-1], color=ps.STRESS_SHADE, lw=0, zorder=0)


# ------------------------------------------------------------- Figure: impossibility

def fig_imposs():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
    a, eps, M = 0.975, 0.01, 6.0
    u = np.linspace(0.9, 1.0, 600)
    q = np.where(u > 1 - eps, M, 0.0)
    ax = axes[0]
    ax.plot(u, q, color=ps.OI["black"])
    ax.fill_between(u, 0, q, where=u >= a, color=ps.ADJ, alpha=0.25, lw=0)
    ax.axvline(a, color="0.4", ls=":", lw=0.9)
    ax.text(a - 0.002, M * 0.55, r"$\alpha$", ha="right", fontsize=9)
    ax.annotate(r"shaded area $=\epsilon M$", xy=(0.995, M * 0.5), xytext=(0.952, M * 0.62),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
    ax.set_xlabel(r"level $u$")
    ax.set_ylabel(r"$\mathrm{VaR}_u(X)$")
    ax.set_yticks([0, M])
    ax.set_yticklabels(["0", r"$M$"])
    ax.set_title(r"(a) Quantile function of $P_{\epsilon,M}$; ES$_\alpha=\epsilon M/(1-\alpha)$",
                 loc="left")
    ax = axes[1]
    e = np.logspace(-5, -1, 300)
    for n, c in ((250, ps.OI["blue"]), (1000, ps.OI["orange"]), (5000, ps.OI["red"])):
        ax.plot(e, (1 - e) ** n, color=c, label=f"$n={n}$")
    ax.axhline(0.9, color="0.4", ls=":", lw=0.9)
    ax.text(2e-2, 0.92, r"$1-\eta = 0.9$", fontsize=7.5, va="bottom", ha="center")
    ax.set_xscale("log")
    ax.set_xlabel(r"tail mass $\epsilon$")
    ax.set_ylabel(r"$P(X_1=\dots=X_n=0)=(1-\epsilon)^n$")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("(b) Probability that the sample shows no tail loss", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_imposs.pdf"))
    plt.close(fig)


# ---------------------------------------------------------- Figure: e-process paths

EP_DESIGNS = [
    ("(a) iid losses, frozen HS", dict(sim.BASE, **sim.IID, nu_data=None, model="hsfrozen", label="ep_iid")),
    ("(b) GARCH-N data, GARCH-N model", dict(sim.BASE, nu_data=None, model="garchn", label="ep_garch")),
    ("(c) volatility break x1.5, HS model", dict(sim.BASE, nu_data=None, model="hs", label="ep_break", break_vol=1.5)),
]
EP_PATHS = 200


def _ep_job(args):
    j, i = args
    cfg = EP_DESIGNS[j][1]
    rng = np.random.default_rng(90_000 + 13 * i + 1000 * j)
    x, sig, _ = sim.simulate_path(cfg, rng)
    v99, _, _, _, _ = sim.forecast_path(x, cfg)
    c0, n = cfg["n_train"], cfg["n_cal"]
    s_add = x[c0:] - v99[c0:]
    s_rat = x[c0:] / v99[c0:]
    return j, {
        "roll": sim.eprocess_path(sim.smoothed_pvals(s_add, n, window=n, rng=rng)),
        "full": sim.eprocess_path(sim.smoothed_pvals(s_add, n, window=None, rng=rng)),
        "ratio": sim.eprocess_path(sim.smoothed_pvals(s_rat, n, window=None, rng=rng)),
    }


def fig_eprocess():
    acc = {j: {"roll": [], "full": [], "ratio": []} for j in range(len(EP_DESIGNS))}
    jobs = [(j, i) for j in range(len(EP_DESIGNS)) for i in range(EP_PATHS)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for j, r in ex.map(_ep_job, jobs, chunksize=10):
            for k, v in r.items():
                acc[j][k].append(v)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=True)
    lab = {"roll": "additive, rolling 250", "full": "additive, full history",
           "ratio": "ratio, full history"}
    col = {"roll": ps.OI["grey"], "full": ps.OI["orange"], "ratio": ps.OI["purple"]}
    sty = {"roll": ":", "full": "--", "ratio": "-"}
    stats_out = {}
    thr = math.log(20)
    for j, ax in enumerate(axes):
        for k in ("roll", "full", "ratio"):
            L = np.array(acc[j][k])
            crossed = np.maximum.accumulate(L, axis=1) >= thr
            share = 100 * crossed.mean(axis=0)
            t = np.arange(1, L.shape[1] + 1)
            ax.plot(t, share, color=col[k], ls=sty[k], label=lab[k])
            stats_out[f"{j}_{k}"] = float(share[-1] / 100)
        ax.axhline(5, color="0.3", ls=":", lw=0.9)
        ax.set_title(EP_DESIGNS[j][0], loc="left")
        ax.set_xlabel("evaluation day")
    axes[0].set_ylabel("paths that crossed $E_t \\geq 20$ (%)")
    axes[0].set_ylim(0, 60)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_eprocess_paths.pdf"))
    plt.close(fig)
    json.dump(stats_out, open(os.path.join(ROOT, "sim", "eprocess_paths.json"), "w"), indent=1)


# ----------------------------------------------------------------- empirical figures

def load_paths(asset, model):
    z = np.load(os.path.join(ROOT, "empirical", f"paths_{asset}_{model}.npz"),
                allow_pickle=True)
    return {k: z[k] for k in z.files}


def fig_spx():
    p = load_paths("SPX", "GARCH-t")
    d = p["dates"].astype("datetime64[D]")
    xe, ve, ee = p["xe"], p["ve"], p["ee"]
    cap = ee + p["l_add"]
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.0), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    shade(ax, d)
    ax.plot(d, 100 * xe, color="0.55", lw=0.4, label="daily loss")
    ax.plot(d, 100 * ee, color=ps.RAW, lw=0.8, ls="--", label="raw ES$_{97.5}$ capital")
    ax.plot(d, 100 * cap, color=ps.ADJ, lw=0.8, label="adjusted capital (0.5% target)")
    hit = xe > cap
    ax.plot(d[hit], 100 * xe[hit], "o", ms=2.2, color=ps.OI["black"],
            label="breach of adjusted capital")
    ax.set_ylabel("loss (%)")
    ax.set_ylim(-2, 12)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax = axes[1]
    shade(ax, d)
    ax.plot(d, 100 * p["l_add"], color=ps.ADJ, label=r"capital add-on $\hat\lambda$")
    ax.plot(d, 100 * p["s_add"], color=ps.OI["orange"], label=r"VaR add-on $\hat s$")
    ax.plot(d, 100 * p["l_es"], color=ps.ALT, label=r"breach-layer add-on (Thm 3)")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_ylabel("add-on (% of position)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_spx_layers.pdf"))
    plt.close(fig)

    W = 250
    raw = np.convolve((xe <= ve).astype(float), np.ones(W) / W, mode="valid")
    adj = np.convolve((xe <= ve + p["s_add"]).astype(float), np.ones(W) / W, mode="valid")
    rat = np.convolve((xe <= ve * p["s_rat"]).astype(float), np.ones(W) / W, mode="valid")
    dd = d[W - 1:]
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    shade(ax, dd)
    ax.plot(dd, 100 * raw, color=ps.RAW, label="raw GARCH-t")
    ax.plot(dd, 100 * adj, color=ps.ADJ, label="adjusted, additive score")
    ax.plot(dd, 100 * rat, color=ps.ALT, ls="--", label="adjusted, ratio score")
    ax.axhline(99, color="0.3", ls=":", lw=0.9)
    ax.set_ylabel("trailing 250-day coverage (%)")
    ax.set_ylim(94, 100.4)
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_spx_coverage.pdf"))
    plt.close(fig)
    summ = {"raw_days_below97": int(np.sum(raw < 0.97)), "adj_days_below97": int(np.sum(adj < 0.97)),
            "ratio_days_below97": int(np.sum(rat < 0.97)),
            "raw_min": float(raw.min()), "adj_min": float(adj.min()), "ratio_min": float(rat.min()),
            "n_windows": int(len(raw))}
    json.dump(summ, open(os.path.join(ROOT, "empirical", "spx_coverage_summary.json"), "w"), indent=1)


def load_emp():
    R = {}
    for f in glob.glob(os.path.join(ROOT, "empirical", "emp_*.json")):
        r = json.load(open(f))
        R[(r["asset"], r["model"])] = r
    return R


def fig_emp_summary():
    R = load_emp()
    rows = [(a, m) for m in MODELS for a in ASSETS]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (kr, ka, kb, target, xl) in zip(axes, [
            ("cov_raw", "cov_adj", "cov_ratio", 99.0, "VaR$_{99}$ coverage (%)"),
            ("viol_raw", "viol_floor", "viol_ratio", 0.5, "capital violation rate (%)")]):
        for yi, (a, m) in zip(y, rows):
            r = R[(a, m)]
            v0, v1, v2 = 100 * r[kr], 100 * r[ka], 100 * r[kb]
            ax.plot([v0, v1], [yi, yi], color="0.75", lw=1.0, zorder=1)
            ax.plot(v0, yi, "o", color=ps.RAW, zorder=2)
            ax.plot(v1, yi, "o", color=ps.ADJ, zorder=3)
            ax.plot(v2, yi, "x", color=ps.ALT, zorder=3)
        ax.axvline(target, color="0.3", ls=":", lw=0.9)
        ax.set_xlabel(xl)
        for k in (6, 12):
            ax.axhline(len(rows) - k - 0.5, color="0.85", lw=0.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{ANAME[a]}, {m}" for a, m in rows], fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_xticks([0.2, 0.5, 1, 2, 5])
    axes[1].set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    h = [plt.Line2D([], [], marker="o", ls="", color=ps.RAW, label="raw"),
         plt.Line2D([], [], marker="o", ls="", color=ps.ADJ, label="additive (floor for capital)"),
         plt.Line2D([], [], marker="x", ls="", color=ps.ALT, label="ratio score")]
    axes[0].legend(handles=h, frameon=False, loc="lower left")
    axes[0].set_title("(a) VaR layer", loc="left")
    axes[1].set_title("(b) ES-as-capital layer", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_emp_summary.pdf"))
    plt.close(fig)


def fig_monitor_years():
    R = load_emp()
    rows = [(a, m) for a in ASSETS for m in MODELS]
    years = sorted({y for r in R.values() for y in r["monitor"]["add"]})
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.6), sharey=True)
    for ax, (k, title) in zip(axes, [("add", "(a) additive VaR score"),
                                      ("ratio", "(b) ratio VaR score"),
                                      ("joint", "(c) joint (VaR, ES) ratio")]):
        M = np.full((len(rows), len(years)), np.nan)
        for i, (a, m) in enumerate(rows):
            d = R[(a, m)]["monitor"][k]
            for j, yv in enumerate(years):
                if yv in d:
                    M[i, j] = float(d[yv])
        cmap = matplotlib.colors.ListedColormap(["#EEF3F8", ps.OI["red"]])
        cmap.set_bad("white")
        ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_xticks(range(0, len(years), 4))
        ax.set_xticklabels(years[::4], rotation=0)
        ax.set_title(title, loc="left")
        for b in (3, 6, 9, 12, 15):
            ax.axhline(b - 0.5, color="white", lw=1.5)
        share = np.nanmean(M)
        ax.set_xlabel(f"year (share flagged {100 * share:.0f}%)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{ANAME[a]}, {m}" for a, m in rows], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "fig_monitor_years.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["imposs", "eprocess", "spx", "emp", "monitor"]
    if "imposs" in which:
        fig_imposs()
    if "eprocess" in which:
        fig_eprocess()
    if "spx" in which:
        fig_spx()
    if "emp" in which:
        fig_emp_summary()
    if "monitor" in which:
        fig_monitor_years()
    print("figures done:", which)
