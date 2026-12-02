"""Write every results table of the paper to tables/*.tex from the saved result files.

Run from the project root after sim/sim.py and empirical/empirical.py:
    /usr/bin/python3 make_tables.py
"""
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)

S = json.load(open(os.path.join(ROOT, "sim", "results.json")))


def sg(design, key):
    for k, v in S.items():
        if k.split(" | ", 1)[1] == design:
            m = v[key]["mean"]
            return float("nan") if m is None else m
    raise KeyError(design)


def sn(design, key):
    for k, v in S.items():
        if k.split(" | ", 1)[1] == design:
            return v[key]["n"]


def pct(v, d=1):
    return "n/a" if v != v else f"{100 * v:.{d}f}"


def num(v, d=2):
    return "n/a" if v != v else f"{v:.{d}f}"


def write(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")


TESTS = [("kupiec", "Kupiec"),
         ("christ_ind", "Christoffersen, independence"),
         ("christ_cc", "Christoffersen, cond.\\ coverage"),
         ("as1", "Acerbi-Sz\\'ekely $Z_1$"),
         ("as2", "Acerbi-Sz\\'ekely $Z_2$"),
         ("mon_single", "Single-score monitor (Prop.~\\ref{prop:anytime})"),
         ("mon_block", "Tail-count monitor, additive (Prop.~\\ref{prop:block})"),
         ("mon_block_ratio", "Tail-count monitor, ratio (Prop.~\\ref{prop:block})"),
         ("ep_roll", "Test martingale, additive, rolling"),
         ("ep_full", "Test martingale, additive, full history"),
         ("ep_ratio", "Test martingale, ratio, full history")]

SIZE = ["iid / HS frozen", "iid / HS", "GARCH-N / GARCH-N", "GARCH-N / HS"]
POWER = ["GARCH-t / GARCH-N", "GARCH-t / HS", "GARCH-t / QGBM",
         "vol break / GARCH-N", "df break / GARCH-N", "vol break / HS"]
ALL = SIZE + POWER
DLAB = {"iid / HS frozen": "iid, frozen HS", "iid / HS": "iid, HS",
        "GARCH-N / GARCH-N": "GARCH-N, GARCH-N", "GARCH-N / HS": "GARCH-N, HS",
        "GARCH-t / GARCH-N": "GARCH-t, GARCH-N", "GARCH-t / HS": "GARCH-t, HS",
        "GARCH-t / QGBM": "GARCH-t, QGBM", "vol break / GARCH-N": "vol break, GARCH-N",
        "df break / GARCH-N": "df break, GARCH-N", "vol break / HS": "vol break, HS"}


def tab_tests(designs, header, name):
    L = ["\\begin{tabular}{l" + "c" * len(designs) + "}", "\\toprule", header, "\\midrule"]
    for k, lab in TESTS:
        L.append(lab + " & " + " & ".join(pct(sg(d, k)) for d in designs) + " \\\\")
        if k in ("as2", "mon_block_ratio"):
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(name, L)


tab_tests(SIZE, " & iid, frozen HS & iid, HS & GARCH-N, GARCH-N & GARCH-N, HS \\\\", "tab_size.tex")
tab_tests(POWER,
          " & \\multicolumn{3}{c}{Misspecified model, GARCH-t data} & "
          "\\multicolumn{3}{c}{Break at the start of evaluation} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
          " & GARCH-N & HS & QGBM & vol, GARCH-N & df, GARCH-N & vol, HS \\\\",
          "tab_power.tex")

# calibration layer
L = ["\\begin{tabular}{lccccc@{\\hskip 14pt}cccc}", "\\toprule",
     " & \\multicolumn{5}{c}{VaR$_{99}$ coverage (target 99)} & "
     "\\multicolumn{4}{c}{Capital violations (target 0.5)} \\\\",
     "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}",
     "Design & true & raw & adj. & floor & ratio & raw & adj. & floor & ratio \\\\", "\\midrule"]
for d in ALL:
    L.append(DLAB[d] + " & " + " & ".join(
        [pct(sg(d, k)) for k in ("cov_true", "cov_raw", "cov_adj", "cov_floor", "cov_ratio")] +
        [pct(sg(d, k)) for k in ("viol_raw", "viol_adj", "viol_floor", "viol_ratio")]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_calib.tex", L)

# ES layer and ACI
L = ["\\begin{tabular}{lccccc@{\\hskip 14pt}cccc}", "\\toprule",
     " & \\multicolumn{5}{c}{Breach layer, Theorems~\\ref{thm:crc}--\\ref{thm:esboundunb}} & "
     "\\multicolumn{4}{c}{Adaptive conformal inference} \\\\",
     "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}",
     "Design & breach/$\\kappa$ & short.\\ raw & short.\\ adj. & ES$>\\hat C$ & add-on & "
     "cov. & $\\infty$ days & viol. & $\\infty$ days \\\\", "\\midrule"]
for d in ALL:
    L.append(DLAB[d] + " & " + " & ".join([
        num(sg(d, "breach_ratio")), num(sg(d, "es_short_raw"), 3), num(sg(d, "es_short_adj"), 3),
        pct(sg(d, "es_below_adj")), pct(sg(d, "rel_cap_es")),
        pct(sg(d, "cov_aci")), pct(sg(d, "inf_aci_var")),
        pct(sg(d, "viol_aci")), pct(sg(d, "inf_aci_cap"))]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_esaci.tex", L)

# ------------------------------------------------------------------- empirical
R = {}
for f in glob.glob(os.path.join(ROOT, "empirical", "emp_*.json")):
    r = json.load(open(f))
    R[(r["asset"], r["model"])] = r
ASSETS = ["SPX", "STOXX50E", "N225", "USDJPY", "TLT", "BTC"]
ANAME = {"SPX": "S\\&P 500", "STOXX50E": "STOXX 50", "N225": "Nikkei", "USDJPY": "USD/JPY",
         "TLT": "TLT", "BTC": "Bitcoin"}
MODELS = ["HS", "GARCH-t", "QGBM"]


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


L = ["\\begin{tabular}{llccccccccc}", "\\toprule",
     " & & \\multicolumn{3}{c}{VaR$_{99}$ coverage} & \\multicolumn{2}{c}{Kupiec $p$} & "
     "\\multicolumn{4}{c}{Capital violations} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-11}",
     "Asset & Model & raw & adj. & ratio & raw & adj. & raw & adj. & floor & ratio \\\\",
     "\\midrule"]
for a in ASSETS:
    for m in MODELS:
        r = R[(a, m)]
        L.append(f"{ANAME[a] if m == 'HS' else ''} & {m} & " + " & ".join([
            pct(r["cov_raw"]), pct(r["cov_adj"]), pct(r["cov_ratio"]),
            pv(r["kupiec_p_raw"]), pv(r["kupiec_p_adj"]),
            pct(r["viol_raw"]), pct(r["viol_adj"]), pct(r["viol_floor"]),
            pct(r["viol_ratio"])]) + " \\\\")
    if a != ASSETS[-1]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_emp.tex", L)

# capital cost, breach layer and monitors
L = ["\\begin{tabular}{llccccccc}", "\\toprule",
     " & & \\multicolumn{2}{c}{Capital cost (\\%)} & \\multicolumn{2}{c}{Breach / $\\kappa$} & "
     "\\multicolumn{3}{c}{Years flagged (\\%)} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}",
     "Asset & Model & floor & ratio & raw & adj. & additive & ratio & joint \\\\", "\\midrule"]
for a in ASSETS:
    for m in MODELS:
        r = R[(a, m)]
        L.append(f"{ANAME[a] if m == 'HS' else ''} & {m} & " + " & ".join([
            f"{100 * r['cost_floor']:.1f}", f"{100 * r['cost_ratio']:+.1f}",
            num(r["breach_ratio_raw"]), num(r["breach_ratio_es"]),
            f"{100 * r['mon_share_add']:.0f}", f"{100 * r['mon_share_ratio']:.0f}",
            f"{100 * r['mon_share_joint']:.0f}"]) + " \\\\")
    if a != ASSETS[-1]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_emp2.tex", L)

# stress windows
WIN = [("GFC2008", "2008--09"), ("COVID2020", "COVID"), ("Rates2022", "2022")]
L = ["\\begin{tabular}{ll" + "cccc" * 1 + "}", "\\toprule",
     "Window & Model & raw & static & floor & ratio \\\\", "\\midrule"]
for w, wl in WIN:
    for m in MODELS:
        s = R[("SPX", m)]["stress"][w]
        L.append(f"{wl if m == 'HS' else ''} & {m} & " + " & ".join(
            pct(s[k]) for k in ("raw", "adj", "floor", "ratio")) + " \\\\")
    if w != WIN[-1][0]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_stress.tex", L)

# robustness
L = ["\\begin{tabular}{llcccccc}", "\\toprule",
     " & & \\multicolumn{3}{c}{Full-sample violations} & \\multicolumn{3}{c}{2022 violations} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
     "Model & Design & static & floor & ratio & static & floor & ratio \\\\", "\\midrule"]
for m in ("HS", "GARCH-t"):
    f = os.path.join(ROOT, "empirical", f"rob_SPX_{m}.json")
    rows = json.load(open(f))
    for i, r in enumerate(rows):
        L.append(f"{m if i == 0 else ''} & window {r['n_cal']}, recal.\\ {r['recal']}d & " + " & ".join(
            pct(r[k]) for k in ("viol_adj", "viol_floor", "viol_ratio",
                                "v2022_adj", "v2022_floor", "v2022_ratio")) + " \\\\")
    if m == "HS":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}"]
write("tab_rob.tex", L)


# psi_1 scale of raw excesses, for the Theorem 4 slack discussion
extra = {}
for a in ASSETS:
    for m in MODELS:
        p = np.load(os.path.join(ROOT, "empirical", f"paths_{a}_{m}.npz"), allow_pickle=True)
        zz = np.maximum(p["xe"] - p["ee"], 0.0)
        lo, hi = 1e-7, 1.0
        for _ in range(100):
            mid = math.sqrt(lo * hi)
            if np.mean(np.exp(np.minimum(zz / mid, 700))) > 2.0:
                lo = mid
            else:
                hi = mid
        b = hi
        n, al = 250, 0.975
        extra[f"{a}_{m}"] = {"b": b, "Bstar": b * math.log(2 * (n + 1)),
                             "slack": b * (1 + math.log(2 * (n + 1))) / ((n + 1) * (1 - al)),
                             "tau": R[(a, m)]["tau"]}
json.dump(extra, open(os.path.join(ROOT, "empirical", "psi1_scales.json"), "w"), indent=1)
print("tables written to", OUT)
