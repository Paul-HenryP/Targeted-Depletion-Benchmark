# The Targeted Depletion Benchmark (TDB)

This repository contains the reproducible Python source code, pinned historical market data, and verification scripts for:

**"The Targeted Depletion Benchmark (TDB): A Stochastic Optimization Model for Labor Cessation and Sequence Risk"**  
by Paul-Henry Paltmann (Institute of Computer Science, University of Tartu)

- **Main Paper (Stochastic TDB, v2):** https://dx.doi.org/10.2139/ssrn.6556206
- **Earlier Deterministic Research Note (v1):** https://dx.doi.org/10.2139/ssrn.6260638
- **Interactive Deterministic Calculator (v1 baseline):** https://tdb-calculator.streamlit.app

## Overview

Traditional retirement heuristics mandate continuous capital accumulation until decumulation, exposing investors to sequence of returns risk (SRR) while over-taxing lifetime labor supply. This repository implements the exact closed-form log-normal threshold ($W_{\text{TDB}}^*$), Monte Carlo verification, realistic return-volatility trade-off frontiers, and an overlapping-cohort historical backtest using Robert Shiller's U.S. market dataset.

## Repository Structure

- `src/01_analytical_and_mc_tdb.py`: Computes the exact closed-form log-normal $W_{\text{TDB}}^*$ (Proposition 1) with 200,000-path Monte Carlo verification. Generates **Table 1** (Confidence Sensitivity), **Table 2** (Isolated Volatility Drag), and **Table 3** (Realistic Accumulation Frontier).
- `src/02_shiller_backtest.py`: Runs forward-aligned 35-year overlapping historical cohorts on Robert Shiller's dataset using total-return equity and constant-maturity 10-year Treasury pricing, Blanchett's real spending decline ($-1\%$/yr), yield-indexed scaling with a $0.5\times$ floor, and the Human Capital Margin Call. Generates **Table 4**.
- `data/shiller_sp500.csv`: Pinned local snapshot of the historical dataset for deterministic replication.

## Setup & Usage

```bash
pip install -r requirements.txt
python src/01_analytical_and_mc_tdb.py
python src/02_shiller_backtest.py
```
## Data Source
Historical S&P 500, CPI, dividend, and 10-year Treasury yield series originate from Robert Shiller's public dataset (datasets/s-and-p-500), cached locally in data/shiller_sp500.csv so results remain invariant to upstream updates.

## License
MIT License. See LICENSE for details.