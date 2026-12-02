# Conformal-backtest

Research data and replication code for *Conformal calibration and backtesting of value-at-risk and expected shortfall forecasts*.

## Requirements

- Python 3.9+
- `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`

```bash
pip install numpy scipy pandas scikit-learn matplotlib
```

## Reproduce all results

```bash
# 1. Monte Carlo simulations and power curves
cd sim
OMP_NUM_THREADS=1 python3 sim.py --reps 1000 --reps-qgbm 300 --jobs 8 --out results.json
OMP_NUM_THREADS=1 python3 fig_power.py

# 2. Empirical application (uses empirical/data_*.csv; run fetch_data.py to re-download from Yahoo Finance)
cd ../empirical
python3 empirical.py grid SPX,STOXX50E,N225,USDJPY,TLT,BTC HS,GARCH-t,QGBM
python3 empirical.py robust SPX HS
python3 empirical.py robust SPX GARCH-t

# 3. Generate LaTeX tables and figures
cd ..
python3 make_tables.py
python3 figures.py
```

## Repository structure

| Path | Description |
|---|---|
| `sim/sim.py` | Monte Carlo study (size, power, calibration, breach layer, ACI); writes `sim/results.json` |
| `sim/fig_power.py` | Break-magnitude power curves; writes `sim/power_curves.json` and `fig_power_curves.pdf` |
| `sim/plotstyle.py` | Shared matplotlib styling (Okabe-Ito color palette) |
| `sim/*.json` | Saved Monte Carlo outputs (`results.json`, `power_curves.json`, `eprocess_paths.json`) |
| `empirical/fetch_data.py` | Downloads daily adjusted closes (2000–2025) from Yahoo Finance |
| `empirical/empirical.py` | Empirical backtesting and calibration grid and robustness checks |
| `empirical/data_*.csv` | Daily close/adjusted-close series for SPX, EURO STOXX 50, Nikkei 225, USD/JPY, TLT, and BTC |
| `empirical/emp_*.json`, `paths_*.npz`, `rob_*.json` | Saved empirical summary metrics, daily paths, and design robustness outputs |
| `empirical/psi1_scales.json`, `spx_coverage_summary.json` | Estimated sub-exponential excess scales and rolling S&P 500 coverage summary |
| `make_tables.py` | Generates all LaTeX results tables in `tables/*.tex` |
| `figures.py` | Generates all paper figures (`fig_*.pdf`) except power curves |
| `tables/*.tex` | Generated LaTeX tables from saved simulation and empirical results |
| `fig_*.pdf` | Generated figures |
