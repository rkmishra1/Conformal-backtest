"""
Monte Carlo study for: Conformal calibration and backtesting of VaR and ES forecasts.

DGPs   : GARCH(1,1) with standard normal or standardized Student-t(5) innovations,
         iid N(0,1) losses, and breaks in volatility or in tail thickness at the start
         of the evaluation window.
Models : HS500 (rolling historical simulation), HS frozen at the end of the training
         block, GARCH-N (Gaussian ML, refit every `refit` days, filtered forward between
         refits), quantile gradient boosting (QGBM).
Layers : split conformal VaR (Theorem 1) with additive and ratio scores, with and
         without the no-cut floor. Binary CRC on the ES-as-capital rule (Theorem 2).
         Winsorized breach CRC and the ES shortfall bound (Theorems 3-4). Adaptive
         conformal inference (Gibbs and Candes, 2021) on trailing scores.
Tests  : Kupiec, Christoffersen independence and conditional coverage, Acerbi-Szekely
         Z1 and Z2 with the null simulated from the forecast's own predictive law, the
         single-score and block tail-count pre-registered monitors (Propositions 3-5),
         and conformal test martingales (Proposition 6), full-history and rolling-window.

Run:   /usr/bin/python3 sim.py --reps 1000 --jobs 8 --out results.json
"""

import argparse
import json
import math
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingRegressor

A_VAR, A_ES = 0.99, 0.975
CAP_TARGET = 0.005                     # violation target of the ES-as-capital rule
U_ES = 0.975 + 0.025 * (np.arange(4) + 0.5) / 4   # quantile levels averaged for QGBM ES
MON_DAYS = (60, 120, 180, 240)         # pre-registered monitoring dates (eval days)
MON_BLOCK = 60                         # block length of the tail-count monitor
N_PERM = 499                           # Monte Carlo permutations for the block monitor
N_AS = 500                             # null simulations for Acerbi-Szekely
ACI_GAMMA = 0.005                      # ACI learning rate


def stable_seed(label):
    return zlib.crc32(label.encode()) % 997


# ------------------------------------------------------------------------------ DGP

def simulate_garch(n, omega, alpha, beta, nu=None, rng=None):
    """Losses x_t (positive = loss) from GARCH(1,1). Returns (x, sigma)."""
    rng = rng or np.random.default_rng()
    scale = math.sqrt((nu - 2) / nu) if nu else 1.0
    z = rng.standard_t(nu, size=n) * scale if nu else rng.standard_normal(size=n)
    x = np.empty(n)
    sig = np.empty(n)
    sig2 = omega / max(1e-12, 1 - alpha - beta)
    for t in range(n):
        sig[t] = math.sqrt(sig2)
        x[t] = sig[t] * z[t]
        sig2 = omega + alpha * x[t] ** 2 + beta * sig2
    return x, sig


def true_var_es(sigma, alpha, nu=None):
    """Conditional VaR and ES of x = sigma * z, z standard normal or standardized t."""
    if nu is None:
        za = stats.norm.ppf(alpha)
        return sigma * za, sigma * stats.norm.pdf(za) / (1 - alpha)
    scale = math.sqrt((nu - 2) / nu)
    xa = stats.t.ppf(alpha, nu)
    var = sigma * xa * scale
    es = sigma * scale * stats.t.pdf(xa, nu) * (nu + xa ** 2) / ((nu - 1) * (1 - alpha))
    return var, es


# --------------------------------------------------------------------- GARCH ML fit

def _garch_nll(params, x, with_t):
    if with_t:
        omega, alpha, beta, lnu = params
        nu = 2.02 + math.exp(min(max(lnu, -3.5), 3.5))
    else:
        omega, alpha, beta = params
        nu = None
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta > 0.9995:
        return 1e10
    n = len(x)
    sig2 = np.empty(n)
    sig2[0] = omega / max(1e-12, 1 - alpha - beta)
    for t in range(1, n):
        sig2[t] = omega + alpha * x[t - 1] ** 2 + beta * sig2[t - 1]
    sig2 = np.maximum(sig2, 1e-14)
    if nu is None:
        return -float(np.sum(-0.5 * np.log(2 * np.pi) - 0.5 * np.log(sig2) - x ** 2 / (2 * sig2)))
    scale = math.sqrt((nu - 2) / nu)
    z2 = (x / np.sqrt(sig2)) ** 2 / scale ** 2
    llnu = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
    ll = np.sum(llnu - 0.5 * (nu + 1) * np.log1p(z2 / nu)) \
        - 0.5 * np.sum(np.log(sig2)) - n * math.log(scale)
    return -float(ll)


def fit_garch(x, with_t=False):
    """ML fit of GARCH(1,1). Returns (omega, alpha, beta) or (omega, alpha, beta, nu)."""
    x = np.asarray(x, float)
    m2 = float(np.mean(x ** 2))
    x0 = [max(m2 * 0.05, 1e-8), 0.08, 0.85] + ([math.log(6.0)] if with_t else [])
    res = optimize.minimize(_garch_nll, x0, args=(x, with_t), method="Nelder-Mead",
                            options={"maxiter": 800, "xatol": 1e-4, "fatol": 1e-7})
    p = res.x
    if with_t:
        return p[0], p[1], p[2], 2.02 + math.exp(min(max(p[3], -3.5), 3.5))
    return p[0], p[1], p[2]


# ------------------------------------------------------------------ forecast models
# Forecasters return (v99, v975, e975). GARCH also exposes its predictive sigma and nu,
# HS its empirical window, which the Acerbi-Szekely null simulation needs. QGBM has no
# predictive law, so its AS tests are not computable.

def hs_forecast(x_hist, window=500):
    w = x_hist[-window:]
    v99 = float(np.quantile(w, A_VAR))
    v975 = float(np.quantile(w, A_ES))
    tail = w[w > v975]
    e975 = float(tail.mean()) if tail.size else v975
    return v99, v975, e975


class GarchModel:
    """GARCH(1,1) forecasts: refit on schedule, filter sigma forward between refits."""

    def __init__(self, with_t):
        self.with_t = with_t
        self.params = None
        self.sig2_next = None
        self.fresh = False

    def _filter(self, x_hist, params):
        om, a, b = params[:3]
        sig2 = om / max(1e-12, 1 - a - b)
        for xt in x_hist:
            sig2 = om + a * xt ** 2 + b * sig2
        return sig2                      # conditional variance of the day after x_hist

    def refit(self, x_hist):
        self.params = fit_garch(x_hist[-1000:], with_t=self.with_t)
        self.sig2_next = self._filter(x_hist, self.params)
        self.fresh = True

    def forecast(self, x_hist):
        """One-step-ahead (sigma, nu) for the day after x_hist."""
        om, a, b = self.params[:3]
        nu = self.params[3] if self.with_t else None
        if not self.fresh:               # advance the filter by the newest loss
            self.sig2_next = om + a * x_hist[-1] ** 2 + b * self.sig2_next
        self.fresh = False
        return math.sqrt(max(self.sig2_next, 1e-14)), nu


def garch_quantities(sig, nu):
    v99, _ = true_var_es(sig, A_VAR, nu=nu)
    v975, e975 = true_var_es(sig, A_ES, nu=nu)
    return v99, v975, e975


def _ewm(v, span):
    a = 2 / (span + 1)
    out = np.empty_like(v)
    acc = v[0]
    for i, val in enumerate(v):
        acc = val if i == 0 else a * val + (1 - a) * acc
        out[i] = acc
    return out


def _features(x):
    """Features at day i use losses up to and including day i (predict day i+1)."""
    return np.column_stack([np.abs(x), x ** 2, _ewm(x ** 2, 22), _ewm(x ** 2, 66)])


class QGBM:
    """Quantile gradient boosting at 99%, 97.5% and four levels in (97.5%, 1) whose
    average approximates ES_97.5 through the integral representation (2.2)."""

    LEVELS = (A_VAR, A_ES) + tuple(float(u) for u in U_ES)

    def __init__(self):
        self.models = None

    def refit(self, x_hist):
        F = _features(x_hist)[:-1]
        y = x_hist[1:]
        self.models = {}
        for lvl in self.LEVELS:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=lvl, max_iter=120, max_leaf_nodes=15,
                learning_rate=0.06, early_stopping=False)
            m.fit(F, y)
            self.models[lvl] = m

    def forecast(self, x_hist):
        f = _features(x_hist[-300:])[-1:].reshape(1, -1)
        q = {lvl: float(m.predict(f)[0]) for lvl, m in self.models.items()}
        v99, v975 = q[A_VAR], q[A_ES]
        e975 = max(float(np.mean([q[float(u)] for u in U_ES])), v975)
        return v99, v975, e975


# ------------------------------------------------------- conformal layers (Thm 1-4)

def score_quantile(scores, level):
    """Order statistic s_(ceil((n+1) level)). +inf if infeasible, -inf if level <= 0."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if level <= 0:
        return -float("inf")
    k = math.ceil((n + 1) * level - 1e-12)
    return float(s[k - 1]) if k <= n else float("inf")


def crc_lambda_winsorized(breaches, B, kappa):
    """Smallest lambda >= 0 with (sum_i min{(b_i - lam)^+, B} + B) / (n+1) <= kappa."""
    d = np.sort(np.asarray(breaches, float))
    n = len(d)
    if B / (n + 1) > kappa:
        return float("inf")

    def crc(lam):
        return (np.sum(np.minimum(np.maximum(d - lam, 0.0), B)) + B) / (n + 1)

    if crc(0.0) <= kappa:
        return 0.0
    lo, hi = 0.0, float(d[-1]) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if crc(mid) <= kappa:
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------------------- classical backtests

def kupiec_lr_stat(exc, n, nominal):
    nv = int(np.sum(exc))
    if nv == 0:
        return -2.0 * n * math.log(1 - nominal)
    lg = lambda q: math.log(min(max(q, 1e-12), 1 - 1e-12))
    pi = nv / n
    return max(2 * ((nv * lg(pi) + (n - nv) * lg(1 - pi))
                    - (nv * lg(nominal) + (n - nv) * lg(1 - nominal))), 0.0)


def christoffersen_ind_stat(exc):
    n00 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 0)))
    n01 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 1)))
    n10 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 0)))
    n11 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 1)))
    if n01 + n10 + n11 == 0:
        return 0.0

    def lg(p):
        return math.log(min(max(p, 1e-12), 1 - 1e-12))

    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    l_ind = (n00 + n10) * lg(1 - pi) + (n01 + n11) * lg(pi)
    l_alt = (n00 * lg(1 - pi01) + (n01 * lg(pi01) if n01 else 0)) + \
            (n10 * lg(1 - pi11) + (n11 * lg(pi11) if n11 else 0))
    return max(2 * (l_alt - l_ind), 0.0)


def as_z(x, v, e):
    """Acerbi-Szekely Z1 and Z2 in the loss convention (large values = risk understated).
    Works on 1-d arrays or on 2-d arrays (rows = simulated paths)."""
    x = np.atleast_2d(x)
    I = x > v
    ratio = np.where(I, x / e, 0.0)
    nt = I.sum(axis=1)
    z1 = np.where(nt > 0, ratio.sum(axis=1) / np.maximum(nt, 1) - 1.0, 0.0)
    z2 = ratio.sum(axis=1) / (x.shape[1] * (1 - A_ES)) - 1.0
    return z1, z2


def as_tests(x, v975, e975, sampler, rng):
    """One-sided AS tests with the null simulated from the forecast's predictive law.
    `sampler(rng, M)` returns an (M, T) array of draws, or is None when no law exists."""
    if sampler is None:
        return float("nan"), float("nan")
    z1, z2 = as_z(x, v975, e975)
    xs = sampler(rng, N_AS)
    s1, s2 = as_z(xs, v975, e975)
    p1 = (1 + np.sum(s1 >= z1[0])) / (N_AS + 1)
    p2 = (1 + np.sum(s2 >= z2[0])) / (N_AS + 1)
    return float(p1 <= 0.05), float(p2 <= 0.05)


# --------------------------------------------- conformal backtests (Props 2-4, Sec 4.3)

def smoothed_pvals(scores, start, window=None, rng=None):
    """Smoothed conformal p-value of scores[t] for t >= start against scores[lo:t],
    lo = 0 (full history) or t - window (rolling). Large scores give small p-values."""
    rng = rng or np.random.default_rng(0)
    out = np.empty(len(scores) - start)
    for j, t in enumerate(range(start, len(scores))):
        lo = 0 if window is None else max(0, t - window)
        past = scores[lo:t]
        gt = float(np.sum(past > scores[t]))
        eq = float(np.sum(past == scores[t]))
        out[j] = (gt + rng.uniform() * (eq + 1.0)) / (len(past) + 1.0)
    return out


KAPPAS = np.array([0.04, 0.1, 0.25, 0.5, 0.8])


def eprocess_path(pvals):
    """log of the mixture conformal test martingale prod_t mean_k k p_t^(k-1)."""
    p = np.clip(np.asarray(pvals, float), 1e-12, 1.0)
    logf = np.log(KAPPAS)[None, :] + (KAPPAS[None, :] - 1.0) * np.log(p)[:, None]
    cum = np.cumsum(logf, axis=0)
    m = cum.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(cum - m), axis=1))


def eprocess_hit(pvals, threshold=20.0):
    lp = eprocess_path(pvals)
    idx = np.nonzero(lp >= math.log(threshold))[0]
    return (True, int(idx[0]) + 1) if idx.size else (False, None)


def single_score_monitor(cal, ev_scores, delta=0.05):
    """Proposition 4: newest score at each monitoring date against frozen calibration."""
    n = len(cal)
    for d in MON_DAYS:
        pb = (1.0 + float(np.sum(cal >= ev_scores[d - 1]))) / (n + 1.0)
        if pb <= delta / len(MON_DAYS):
            return True
    return False


def tail_count(pooled, labels, q=0.9):
    """Number of labelled scores above the empirical q-quantile of the pooled sample."""
    thr = np.quantile(pooled, q)
    return (pooled[labels] > thr).sum(axis=-1)


def perm_pvalue(ref, block, rng, n_perm=N_PERM):
    """Monte Carlo permutation p-value of the tail-count statistic of `block` against
    `ref`. Exact under exchangeability of the pooled scores (Proposition 5)."""
    pooled = np.concatenate([ref, block])
    n, m = len(ref), len(block)
    t_obs = tail_count(pooled, np.arange(n, n + m))
    keys = rng.random((n_perm, n + m))
    sel = np.argpartition(keys, m, axis=1)[:, :m]
    t_perm = tail_count(pooled, sel)
    return (1.0 + np.sum(t_perm >= t_obs)) / (n_perm + 1.0)


def block_rank_monitor(cal, ev_scores, rng, delta=0.05):
    """Proposition 5: tail count of the latest block against frozen calibration scores,
    Monte Carlo permutation p-value, Bonferroni over the monitoring dates."""
    for d in MON_DAYS:
        if perm_pvalue(cal, ev_scores[d - MON_BLOCK:d], rng) <= delta / len(MON_DAYS):
            return True
    return False


# ---------------------------------------------------------------- adaptive layer

def aci_run(scores, base, x, ev0, total, n_ref, target, gamma):
    """Gibbs-Candes ACI: miscoverage a_t, a_{t+1} = a_t + gamma (target - err_t),
    threshold = base_t + order-statistic quantile of trailing n_ref scores at 1 - a_t.
    Returns (violation rate, share of days with an unbounded threshold)."""
    a_t = target
    viol, inf_days = 0, 0
    for t in range(ev0, total):
        q = score_quantile(scores[t - n_ref:t], 1.0 - a_t)
        if math.isinf(q) and q > 0:
            inf_days += 1
        err = int(x[t] > base[t] + q)
        viol += err
        a_t = a_t + gamma * (target - err)
    T = total - ev0
    return viol / T, inf_days / T


# ---------------------------------------------------------------------- one path

def forecast_path(x, cfg):
    """Run the forecaster over calibration and evaluation days."""
    n_train, n_cal = cfg["n_train"], cfg["n_cal"]
    total = len(x)
    cal0 = n_train
    kind = cfg["model"]
    v99 = np.full(total, np.nan)
    v975 = np.full(total, np.nan)
    e975 = np.full(total, np.nan)
    psig = np.full(total, np.nan)
    pnu = None
    model = GarchModel(with_t=False) if kind == "garchn" else (QGBM() if kind == "qgbm" else None)
    frozen = hs_forecast(x[:cal0]) if kind == "hsfrozen" else None
    for t in range(cal0, total):
        hist = x[max(0, t - 1000):t]
        if model is not None and (t == cal0 or (t - cal0) % cfg["refit"] == 0):
            model.refit(hist)
        if kind == "hs":
            v99[t], v975[t], e975[t] = hs_forecast(hist)
        elif kind == "hsfrozen":
            v99[t], v975[t], e975[t] = frozen
        elif kind == "garchn":
            s, pnu = model.forecast(hist)
            psig[t] = s
            v99[t], v975[t], e975[t] = garch_quantities(s, pnu)
        else:
            v99[t], v975[t], e975[t] = model.forecast(hist)
    return v99, v975, e975, psig, pnu


def path_analysis(x, sig, eval_nu, cfg, rng):
    n_train, n_cal, n_eval = cfg["n_train"], cfg["n_cal"], cfg["n_eval"]
    total = len(x)
    cal0, ev0 = n_train, n_train + n_cal
    kind = cfg["model"]
    v99, v975, e975, psig, pnu = forecast_path(x, cfg)

    ev = slice(ev0, total)
    cal = slice(cal0, ev0)
    xe, ve, v5e, ee = x[ev], v99[ev], v975[ev], e975[ev]

    # ---- Theorem 1: split conformal VaR, additive and ratio scores, with floor
    cal_add = x[cal] - v99[cal]
    hat_s = score_quantile(cal_add, A_VAR)
    pos = bool(np.all(v99[cal0:] > 0) and np.all(e975[cal0:] > 0))
    cal_rat = x[cal] / v99[cal] if pos else None
    hat_r = score_quantile(cal_rat, A_VAR) if pos else float("nan")

    # ---- Theorem 2 (binary): violation control at 0.5% on ES-as-capital
    cap_add = x[cal] - e975[cal]
    hat_lam = score_quantile(cap_add, 1 - CAP_TARGET)
    hat_lr = score_quantile(x[cal] / e975[cal], 1 - CAP_TARGET) if pos else float("nan")

    # ---- Theorems 3-4: winsorized breach CRC, kappa = (1 - A_ES) tau
    uncond_vol = math.sqrt(cfg["omega"] / max(1e-12, 1 - cfg["alpha"] - cfg["beta"]))
    tau = 2.0 * uncond_vol
    B = 10.0 * uncond_vol
    kappa = (1 - A_ES) * tau
    lam_es = crc_lambda_winsorized(np.maximum(cap_add, 0.0), B, kappa)
    c_es = ee + lam_es
    _, es_true = true_var_es(sig[ev], A_ES, nu=eval_nu)
    var_true, _ = true_var_es(sig[ev], A_VAR, nu=eval_nu)

    out = {
        "cov_true": float(np.mean(xe <= var_true)),
        "cov_raw": float(np.mean(xe <= ve)),
        "cov_adj": float(np.mean(xe <= ve + hat_s)),
        "cov_floor": float(np.mean(xe <= ve + max(hat_s, 0.0))),
        "cov_ratio": float(np.mean(xe <= ve * hat_r)) if pos else float("nan"),
        "viol_raw": float(np.mean(xe > ee)),
        "viol_adj": float(np.mean(xe > ee + hat_lam)),
        "viol_floor": float(np.mean(xe > ee + max(hat_lam, 0.0))),
        "viol_ratio": float(np.mean(xe > ee * hat_lr)) if pos else float("nan"),
        "breach_ratio": float(np.mean(np.minimum(np.maximum(xe - c_es, 0.0), B)) / kappa),
        "es_short_raw": float(np.mean(np.maximum(es_true - ee, 0.0)) / tau),
        "es_short_adj": float(np.mean(np.maximum(es_true - c_es, 0.0)) / tau),
        "es_below_raw": float(np.mean(es_true > ee)),
        "es_below_adj": float(np.mean(es_true > c_es)),
        "hat_s": float(hat_s), "lam_viol": float(hat_lam), "lam_es": float(lam_es),
        "rel_cap_es": float(np.mean(lam_es / ee)),
    }

    # ---- adaptive conformal inference on trailing additive scores
    miss, out["inf_aci_var"] = aci_run(x - v99, v99, x, ev0, total, n_cal,
                                       1 - A_VAR, ACI_GAMMA)
    out["cov_aci"] = 1.0 - miss
    out["viol_aci"], out["inf_aci_cap"] = aci_run(x - e975, e975, x, ev0, total, n_cal,
                                                   CAP_TARGET, ACI_GAMMA)

    # ---- classical backtests on the raw forecasts
    exc = (xe > ve).astype(int)
    lr_uc = kupiec_lr_stat(exc, n_eval, 1 - A_VAR)
    lr_ind = christoffersen_ind_stat(exc)
    out["kupiec"] = float(1 - stats.chi2.cdf(lr_uc, 1) <= 0.05)
    out["christ_ind"] = float(1 - stats.chi2.cdf(lr_ind, 1) <= 0.05)
    out["christ_cc"] = float(1 - stats.chi2.cdf(lr_uc + lr_ind, 2) <= 0.05)

    if kind == "garchn":
        sg = psig[ev]

        def sampler(r, M):
            return r.standard_normal(size=(M, len(sg))) * sg[None, :]
    elif kind == "hs":
        starts = np.arange(ev0, total) - 500

        def sampler(r, M):
            return x[starts[None, :] + r.integers(0, 500, size=(M, n_eval))]
    elif kind == "hsfrozen":
        w = x[cal0 - 500:cal0]

        def sampler(r, M):
            return w[r.integers(0, 500, size=(M, n_eval))]
    else:
        sampler = None
    out["as1"], out["as2"] = as_tests(xe, v5e, ee, sampler, rng)

    # ---- conformal monitors and test martingales
    ev_add = xe - ve
    out["mon_single"] = float(single_score_monitor(cal_add, ev_add))
    out["mon_block"] = float(block_rank_monitor(cal_add, ev_add, rng))
    out["mon_block_ratio"] = float(block_rank_monitor(cal_rat, xe / ve, rng)) if pos \
        else float("nan")

    s_add = x[cal0:total] - v99[cal0:total]
    for tag, win in (("roll", n_cal), ("full", None)):
        hit, day = eprocess_hit(smoothed_pvals(s_add, n_cal, window=win, rng=rng))
        out[f"ep_{tag}"] = float(hit)
        out[f"ep_{tag}_day"] = float(day) if hit else float("nan")
    if pos:
        s_rat = x[cal0:total] / v99[cal0:total]
        hit, day = eprocess_hit(smoothed_pvals(s_rat, n_cal, window=None, rng=rng))
        out["ep_ratio"] = float(hit)
        out["ep_ratio_day"] = float(day) if hit else float("nan")
    else:
        out["ep_ratio"] = out["ep_ratio_day"] = float("nan")
    return out


def simulate_path(cfg, rng):
    n_train, n_cal, n_eval = cfg["n_train"], cfg["n_cal"], cfg["n_eval"]
    nu_data = cfg["nu_data"]
    if cfg.get("break_vol"):
        x1, s1 = simulate_garch(n_train + n_cal, cfg["omega"], cfg["alpha"], cfg["beta"],
                                nu=nu_data, rng=rng)
        x2, s2 = simulate_garch(n_eval, cfg["omega"] * cfg["break_vol"] ** 2,
                                cfg["alpha"], cfg["beta"], nu=nu_data, rng=rng)
        return np.concatenate([x1, x2]), np.concatenate([s1, s2]), nu_data
    if cfg.get("break_nu"):
        x1, s1 = simulate_garch(n_train + n_cal, cfg["omega"], cfg["alpha"], cfg["beta"],
                                nu=nu_data, rng=rng)
        x2, s2 = simulate_garch(n_eval, cfg["omega"], cfg["alpha"], cfg["beta"],
                                nu=cfg["break_nu"], rng=rng)
        return np.concatenate([x1, x2]), np.concatenate([s1, s2]), cfg["break_nu"]
    x, sig = simulate_garch(n_train + n_cal + n_eval, cfg["omega"], cfg["alpha"],
                            cfg["beta"], nu=nu_data, rng=rng)
    return x, sig, nu_data


def run_one(args):
    cfg, seed = args
    rng = np.random.default_rng(seed)
    x, sig, eval_nu = simulate_path(cfg, rng)
    return path_analysis(x, sig, eval_nu, cfg, rng)


# ------------------------------------------------------------------- configurations

BASE = dict(omega=5e-6, alpha=0.08, beta=0.90, n_train=1000, n_cal=250, n_eval=250,
            refit=250)
IID = dict(omega=1.0, alpha=0.0, beta=0.0)


def make_configs():
    return [
        ("size",  dict(BASE, **IID, nu_data=None, model="hsfrozen", label="iid / HS frozen")),
        ("size",  dict(BASE, **IID, nu_data=None, model="hs", label="iid / HS")),
        ("size",  dict(BASE, nu_data=None, model="garchn", label="GARCH-N / GARCH-N")),
        ("size",  dict(BASE, nu_data=None, model="hs",     label="GARCH-N / HS")),
        ("power", dict(BASE, nu_data=5,    model="garchn", label="GARCH-t / GARCH-N")),
        ("power", dict(BASE, nu_data=5,    model="hs",     label="GARCH-t / HS")),
        ("power", dict(BASE, nu_data=5,    model="qgbm",   label="GARCH-t / QGBM")),
        ("power", dict(BASE, nu_data=None, model="garchn", label="vol break / GARCH-N", break_vol=1.5)),
        ("power", dict(BASE, nu_data=5,    model="garchn", label="df break / GARCH-N", break_nu=3.0)),
        ("power", dict(BASE, nu_data=None, model="hs",     label="vol break / HS", break_vol=1.5)),
    ]


def run_chunk(job):
    kind, cfg, seeds = job
    return kind, cfg["label"], [run_one((cfg, sd)) for sd in seeds]


def summarize(results):
    summary = {}
    for (kind, label), rs in sorted(results.items()):
        agg = {}
        for k in rs[0]:
            vals = np.array([r[k] for r in rs], float)
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                agg[k] = {"mean": None, "sd": None, "n": 0}
            else:
                agg[k] = {"mean": float(vals.mean()), "sd": float(vals.std()),
                          "n": int(len(vals))}
        summary[f"{kind} | {label}"] = agg
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--reps-qgbm", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=str, default="results.json")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    cfgs = make_configs()
    if args.only:
        keys = [k.strip() for k in args.only.split(",")]
        cfgs = [(k, c) for k, c in cfgs if any(s in c["label"] for s in keys)]
    jobs = []
    for kind, cfg in cfgs:
        reps = args.reps_qgbm if cfg["model"] == "qgbm" else args.reps
        for ch in np.array_split(np.arange(reps), args.jobs * 4):
            seeds = [args.seed0 + int(c) + stable_seed(cfg["label"]) * 100000 for c in ch]
            if seeds:
                jobs.append((kind, cfg, seeds))
    t0 = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for kind, label, rs in ex.map(run_chunk, jobs):
            results.setdefault((kind, label), []).extend(rs)
    summary = summarize(results)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"elapsed {time.time() - t0:.0f}s")
    for name, agg in summary.items():
        print(name, {k: (round(v["mean"], 4) if v["mean"] is not None else None)
                     for k, v in agg.items()})


if __name__ == "__main__":
    main()
