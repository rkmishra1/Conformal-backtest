"""
Empirical application: conformal calibration and backtesting on daily data, 2000-2025.
Reuses the machinery of ../sim/sim.py.

Per asset and forecast model: raw vs conformally adjusted 99% VaR (additive and ratio
scores), raw vs CRC-adjusted ES-as-capital (0.5% violation target, with and without the
no-cut floor), the realized winsorized breach of the ES layer against its tolerance
(Theorems 2-4), the capital cost of each layer, Kupiec tests, and yearly pre-registered
block tail-count monitors on additive, ratio and joint (VaR, ES) scores.

Run:  /usr/bin/python3 empirical.py grid SPX,STOXX50E HS,GARCH-t,QGBM
      /usr/bin/python3 empirical.py robust SPX HS
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from sim import (GarchModel, QGBM, hs_forecast, garch_quantities, score_quantile,
                 crc_lambda_winsorized, kupiec_lr_stat, perm_pvalue, A_VAR, A_ES,
                 CAP_TARGET, MON_BLOCK)

N_TRAIN, REFIT = 1000, 100
STRESS = {"GFC2008": ("2008-09-01", "2009-03-31"),
          "COVID2020": ("2020-02-20", "2020-04-30"),
          "Rates2022": ("2022-01-01", "2022-10-31")}


def load_losses(asset):
    df = pd.read_csv(os.path.join(HERE, f"data_{asset}.csv"), parse_dates=["date"])
    df = df.dropna(subset=["adjclose"])
    px = df["adjclose"].astype(float).values
    dates = df["date"].dt.strftime("%Y-%m-%d").values
    r = np.diff(np.log(px))
    keep = np.isfinite(r)
    return dates[1:][keep], -r[keep]          # loss on a unit long position


def forecasts(x, model, start):
    n = len(x)
    v99 = np.full(n, np.nan)
    v975 = np.full(n, np.nan)
    e975 = np.full(n, np.nan)
    m = None
    for t in range(start, n):
        hist = x[max(0, t - 1000):t]
        if model == "HS":
            v99[t], v975[t], e975[t] = hs_forecast(hist)
            continue
        if m is None or (t - start) % REFIT == 0:
            if m is None:
                m = GarchModel(with_t=(model == "GARCH-t")) if model.startswith("GARCH") else QGBM()
            m.refit(hist)
        if model.startswith("GARCH"):
            s, nu = m.forecast(hist)
            v99[t], v975[t], e975[t] = garch_quantities(s, nu)
        else:
            v99[t], v975[t], e975[t] = m.forecast(hist)
    return v99, v975, e975


def yearly_monitor(dates_all, scores, ev0, n_cal, rng, delta=0.05):
    """For each full calendar year in the evaluation sample: freeze the n_cal scores
    before the first trading day of the year, test the tail count of the 60-day blocks
    ending on days 60, 120, 180 and 240 of the year, Bonferroni delta/4."""
    years = sorted({d[:4] for d in dates_all[ev0:]})
    out = {}
    for y in years:
        idx = np.nonzero([d.startswith(y) for d in dates_all])[0]
        idx = idx[idx >= ev0]
        if len(idx) < 240 or idx[0] - n_cal < 0:
            continue
        j0 = idx[0]
        ref = scores[j0 - n_cal:j0]
        fired = False
        for d in (60, 120, 180, 240):
            block = scores[j0 + d - MON_BLOCK:j0 + d]
            if perm_pvalue(ref, block, rng) <= delta / 4:
                fired = True
                break
        out[y] = bool(fired)
    return out


def rolling_layers(x, base, ev0, n, n_cal, recal, fn):
    """Recompute an adjustment every `recal` days from the trailing n_cal scores."""
    path = np.full(n, np.nan)
    for t in range(ev0, n, recal):
        path[t:t + recal] = fn(slice(t - n_cal, t))
    return path


def run(asset, model, recal=60, n_cal=250, save=True, ev_pad=250):
    rng = np.random.default_rng(zlib_seed(asset + model))
    dates, x = load_losses(asset)
    n = len(x)
    ev0 = N_TRAIN + max(n_cal, ev_pad)
    v99, v975, e975 = forecasts(x, model, N_TRAIN)
    ev = slice(ev0, n)
    xe, ve, ee = x[ev], v99[ev], e975[ev]
    assert np.all(v99[N_TRAIN:] > 0) and np.all(e975[N_TRAIN:] > 0), "nonpositive forecast"
    sig_train = float(np.std(x[:N_TRAIN]))
    tau = 2.0 * sig_train
    B = 10.0 * sig_train
    kappa = (1 - A_ES) * tau

    s_add = rolling_layers(x, v99, ev0, n, n_cal, recal,
                           lambda w: score_quantile(x[w] - v99[w], A_VAR))[ev]
    s_rat = rolling_layers(x, v99, ev0, n, n_cal, recal,
                           lambda w: score_quantile(x[w] / v99[w], A_VAR))[ev]
    l_add = rolling_layers(x, e975, ev0, n, n_cal, recal,
                           lambda w: score_quantile(x[w] - e975[w], 1 - CAP_TARGET))[ev]
    l_rat = rolling_layers(x, e975, ev0, n, n_cal, recal,
                           lambda w: score_quantile(x[w] / e975[w], 1 - CAP_TARGET))[ev]
    l_es = rolling_layers(x, e975, ev0, n, n_cal, recal,
                          lambda w: crc_lambda_winsorized(np.maximum(x[w] - e975[w], 0.0),
                                                          B, kappa))[ev]
    cap_adj = ee + l_add
    cap_flr = ee + np.maximum(l_add, 0.0)
    cap_rat = ee * l_rat
    cap_es = ee + l_es

    def kup(exc):
        return float(1 - stats.chi2.cdf(kupiec_lr_stat(exc, len(exc), 1 - A_VAR), 1))

    def window(a, b, cap):
        m = (dates[ev] >= a) & (dates[ev] <= b)
        return float(np.mean(xe[m] > cap[m])) if m.sum() >= 20 else None

    out = {
        "asset": asset, "model": model, "recal": recal, "n_cal": n_cal,
        "n_eval": int(len(xe)), "first_eval": dates[ev0], "last_eval": dates[-1],
        "cov_raw": float(np.mean(xe <= ve)),
        "cov_adj": float(np.mean(xe <= ve + s_add)),
        "cov_floor": float(np.mean(xe <= ve + np.maximum(s_add, 0.0))),
        "cov_ratio": float(np.mean(xe <= ve * s_rat)),
        "kupiec_p_raw": kup((xe > ve).astype(int)),
        "kupiec_p_adj": kup((xe > ve + s_add).astype(int)),
        "kupiec_p_ratio": kup((xe > ve * s_rat).astype(int)),
        "viol_raw": float(np.mean(xe > ee)),
        "viol_adj": float(np.mean(xe > cap_adj)),
        "viol_floor": float(np.mean(xe > cap_flr)),
        "viol_ratio": float(np.mean(xe > cap_rat)),
        "breach_ratio_raw": float(np.mean(np.minimum(np.maximum(xe - ee, 0.0), B)) / kappa),
        "breach_ratio_es": float(np.mean(np.minimum(np.maximum(xe - cap_es, 0.0), B)) / kappa),
        "cost_es": float(np.mean(cap_es) / np.mean(ee) - 1.0),
        "cost_floor": float(np.mean(cap_flr) / np.mean(ee) - 1.0),
        "cost_ratio": float(np.mean(cap_rat) / np.mean(ee) - 1.0),
        "tau": tau, "kappa": kappa, "B": B,
        "stress": {k: {"raw": window(a, b, ee), "adj": window(a, b, cap_adj),
                       "floor": window(a, b, cap_flr), "ratio": window(a, b, cap_rat)}
                   for k, (a, b) in STRESS.items()},
    }

    j = np.maximum(x - v975, 0.0) / ((1 - A_ES) * np.maximum(e975 - v975, 1e-8))
    mon = {"add": yearly_monitor(dates, x - v99, ev0, n_cal, rng),
           "ratio": yearly_monitor(dates, x / v99, ev0, n_cal, rng),
           "joint": yearly_monitor(dates, np.minimum(j, 50.0), ev0, n_cal, rng)}
    out["monitor"] = mon
    for k, d in mon.items():
        out[f"mon_share_{k}"] = float(np.mean(list(d.values()))) if d else None

    if save:
        np.savez(os.path.join(HERE, f"paths_{asset}_{model}.npz"), dates=dates[ev], xe=xe,
                 ve=ve, ee=ee, s_add=s_add, s_rat=s_rat, l_add=l_add, l_rat=l_rat,
                 l_es=l_es)
    return out


def zlib_seed(s):
    import zlib
    return zlib.crc32(s.encode())


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "grid":
        for a in sys.argv[2].split(","):
            for m in sys.argv[3].split(","):
                t0 = time.time()
                r = run(a, m)
                with open(os.path.join(HERE, f"emp_{a}_{m}.json"), "w") as f:
                    json.dump(r, f, indent=1)
                print(f"{a:8s} {m:8s} {time.time()-t0:5.1f}s cov {r['cov_raw']:.4f}->"
                      f"{r['cov_adj']:.4f}/{r['cov_ratio']:.4f} viol {r['viol_raw']:.4f}->"
                      f"{r['viol_adj']:.4f}/{r['viol_floor']:.4f}/{r['viol_ratio']:.4f} "
                      f"breach {r['breach_ratio_raw']:.2f}->{r['breach_ratio_es']:.2f} "
                      f"mon {r['mon_share_add']:.2f}/{r['mon_share_ratio']:.2f}/"
                      f"{r['mon_share_joint']:.2f}", flush=True)
    elif mode == "robust":
        asset, model = sys.argv[2], sys.argv[3]
        res = []
        for n_cal in (250, 500):
            for recal in (20, 60, 125):
                r = run(asset, model, recal=recal, n_cal=n_cal, save=False, ev_pad=500)
                keep = {k: r[k] for k in ("recal", "n_cal", "cov_adj", "cov_floor",
                                          "viol_adj", "viol_floor", "viol_ratio")}
                keep["v2022_adj"] = r["stress"]["Rates2022"]["adj"]
                keep["v2022_floor"] = r["stress"]["Rates2022"]["floor"]
                keep["v2022_ratio"] = r["stress"]["Rates2022"]["ratio"]
                res.append(keep)
                print(asset, model, keep, flush=True)
        with open(os.path.join(HERE, f"rob_{asset}_{model}.json"), "w") as f:
            json.dump(res, f, indent=1)
