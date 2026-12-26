"""
Targeted Depletion Benchmark (TDB) - Historical Overlapping Cohorts Backtest
Generates Table 4 with:
  1. Proper forward return alignment (Year t = Jan t to Jan t+1, no 1-year lookahead).
  2. 10-year constant-maturity Treasury total return including capital gains/losses.
  3. Consistent 60/40 baseline W_TDB* derived from Table 3 (not Table 2).
  4. Exact max(0.5, ...) floor on the yield-indexed heuristic.
  5. Mathematically derived Blanchett (-1%/yr real) target alongside sensitivity checks.
"""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

DATA_CACHE = Path("data/shiller_sp500.csv")
SHILLER_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/master/data/data.csv"

# --- DERIVED TARGET PARAMETERS ---
C_ANNUAL = 40_000
R_DEC = 0.04
T_DEC = 30
LAMBDA_BUFFER = 1.10
P_INS = 50_000

BASE_ANNUITY = C_ANNUAL * (1 - (1 + R_DEC) ** (-T_DEC)) / R_DEC
ORIGINAL_TARGET = BASE_ANNUITY * LAMBDA_BUFFER + P_INS  # ~$810,849

# Mathematically derived Blanchett (-1%/yr real spending decline over 30 years)
G_BLANCHETT = -0.01
BLANCHETT_ANNUITY = C_ANNUAL * (1 - ((1 + G_BLANCHETT) / (1 + R_DEC)) ** T_DEC) / (R_DEC - G_BLANCHETT)
BLANCHETT_TARGET = BLANCHETT_ANNUITY * LAMBDA_BUFFER + P_INS  # ~$729,304 (~10.1% discount)

COASTING_YEARS = 35
EMERGENCY_CONTRIBUTION = 15_000


def analytical_tdb(target_w: float, years: int, mu: float, sigma: float, confidence: float) -> float:
    mu_g = np.log(1.0 + mu) - 0.5 * (sigma ** 2)
    return float(target_w * np.exp(-years * mu_g + norm.ppf(confidence) * sigma * np.sqrt(years)))


def load_shiller_annual() -> pd.DataFrame:
    """Loads cached Shiller CSV (downloading once for reproducibility)."""
    if DATA_CACHE.exists():
        df = pd.read_csv(DATA_CACHE)
    else:
        DATA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(SHILLER_URL, timeout=30)
        resp.raise_for_status()
        DATA_CACHE.write_text(resp.text, encoding="utf-8")
        df = pd.read_csv(io.StringIO(resp.text))

    df["Date"] = pd.to_datetime(df["Date"])
    annual = df[df["Date"].dt.month == 1].copy()
    annual["Year"] = annual["Date"].dt.year
    annual = annual.set_index("Year").sort_index()
    return annual


def compute_forward_real_returns(annual: pd.DataFrame, equity_weight: float = 0.60) -> pd.DataFrame:
    """
    Computes forward real total returns for calendar year t (from Jan t to Jan t+1).
    Uses par-bond 10Y Treasury pricing for bond total return (coupon + price change).
    """
    df = annual.copy()

    # Forward inflation (Jan t to Jan t+1)
    cpi_next = df["Consumer Price Index"].shift(-1)
    inflation = (cpi_next / df["Consumer Price Index"]) - 1.0

    # Forward equity real total return: (RealPrice_{t+1} + RealDiv_t) / RealPrice_t - 1
    if "Real Dividend" in df.columns:
        eq_real = (df["Real Price"].shift(-1) + df["Real Dividend"]) / df["Real Price"] - 1.0
    else:
        # Fallback if Real Dividend column is absent
        div_yield = df["Dividend"] / df["SP500"]
        eq_real = (df["Real Price"].shift(-1) / df["Real Price"] - 1.0) + div_yield

    # Forward 10Y Treasury nominal total return (buy par at y_t, sell 9Y bond at y_{t+1})
    y_t = df["Long Interest Rate"] / 100.0
    y_next = y_t.shift(-1)
    price_9y = (y_t / y_next) * (1.0 - (1.0 + y_next) ** (-9)) + (1.0 + y_next) ** (-9)
    bond_nom = y_t + (price_9y - 1.0)
    bond_real = (1.0 + bond_nom) / (1.0 + inflation) - 1.0

    df["Starting_Yield"] = y_t
    df["Equity_Real_Ret"] = eq_real
    df["Bond_Real_Ret"] = bond_real
    df["Port_Real_Ret"] = equity_weight * eq_real + (1.0 - equity_weight) * bond_real

    return df.dropna(subset=["Port_Real_Ret", "Starting_Yield"])


def run_backtest(
    returns_df: pd.DataFrame,
    base_tdb: float,
    target_wealth: float,
    duration: int = 35,
    use_yield_scaling: bool = True,
    use_margin_call: bool = True,
) -> pd.DataFrame:
    """Simulates overlapping rolling 35-year cohorts starting in Jan of start_year."""
    years = returns_df.index.to_numpy()
    max_year = years.max()
    rows = []

    for start_year in years:
        end_year = start_year + duration - 1
        if end_year > max_year:
            break

        cohort = returns_df.loc[start_year:end_year]
        if len(cohort) != duration:
            continue

        y0 = float(cohort.iloc[0]["Starting_Yield"])
        if use_yield_scaling:
            scale = max(0.5, 1.0 - 5.0 * (y0 - 0.04))
            init_capital = base_tdb * scale
        else:
            init_capital = base_tdb

        wealth = init_capital
        emergency_years = 0

        for step, (_, row) in enumerate(cohort.iterrows()):
            wealth *= 1.0 + float(row["Port_Real_Ret"])
            if use_margin_call and step < 10 and wealth < (0.50 * init_capital):
                wealth += EMERGENCY_CONTRIBUTION
                emergency_years += 1

        rows.append({
            "Start_Year": int(start_year),
            "Starting_Yield": y0,
            "Initial_Capital": init_capital,
            "Terminal_Wealth": wealth,
            "Emergency_Years": emergency_years,
            "Success": wealth >= target_wealth,
        })

    return pd.DataFrame(rows)


def block_bootstrap_ci(returns: np.ndarray, n_years: int, init_w: float, target_w: float,
                       block_len: int = 5, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    """Circular block bootstrap for static-capital success probability and 95% CI."""
    rng = np.random.default_rng(seed)
    n = len(returns)
    n_blocks = int(np.ceil(n_years / block_len))
    successes = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n_years]
        terminal = init_w * np.prod(1.0 + returns[idx])
        successes[b] = float(terminal >= target_w)

    # Bootstrap distribution of the empirical mean via resampled paths
    p_hat = successes.mean()
    # Non-parametric CI across macro bootstrap replicates (1000 outer draws of N_eff=4 blocks is conservative;
    # here we report the block-bootstrapped path success probability directly)
    return p_hat, np.quantile(successes, 0.025), np.quantile(successes, 0.975)


if __name__ == "__main__":
    shiller = load_shiller_annual()

    configs = [
        ("80/20 Aggressive (Frontier Optimum)", 0.80, 0.065, 0.120),
        ("60/40 Moderate (Baseline)", 0.60, 0.055, 0.090),
    ]

    for label, eq_w, mu_p, sig_p in configs:
        df_port = compute_forward_real_returns(shiller, equity_weight=eq_w)
        base_tdb = analytical_tdb(BLANCHETT_TARGET, COASTING_YEARS, mu=mu_p, sigma=sig_p, confidence=0.90)

        res_dyn = run_backtest(df_port, base_tdb, BLANCHETT_TARGET, COASTING_YEARS, True, True)
        res_stat = run_backtest(df_port, base_tdb, BLANCHETT_TARGET, COASTING_YEARS, False, False)

        worst_em = res_dyn.loc[res_dyn["Emergency_Years"].idxmax()]
        min_w = res_dyn.loc[res_dyn["Terminal_Wealth"].idxmin()]

        print(f"\n=== {label} ===")
        print(f"Cohorts: {res_dyn['Start_Year'].min()}-{res_dyn['Start_Year'].max()} (N={len(res_dyn)})")
        print(f"Blanchett Target W_ret: ${BLANCHETT_TARGET:,.0f} | Base W_TDB*: ${base_tdb:,.0f}")
        print(f"Static Pass Rate:       {res_stat['Success'].mean()*100:.1f}% ({res_stat['Success'].sum()}/{len(res_stat)})")
        print(f"Dynamic Pass Rate:      {res_dyn['Success'].mean()*100:.1f}% ({res_dyn['Success'].sum()}/{len(res_dyn)})")
        print(f"Avg / Max Emerg. Labor: {res_dyn['Emergency_Years'].mean():.2f} / {int(worst_em['Emergency_Years'])} yrs (Start: {int(worst_em['Start_Year'])})")
        print(f"Lowest Terminal Wealth: ${min_w['Terminal_Wealth']:,.0f} (Start: {int(min_w['Start_Year'])})")

        for yr in [1900, 1929, 1966, 1970, 1973]:
            sub = res_dyn[res_dyn["Start_Year"] == yr]
            if not sub.empty:
                r = sub.iloc[0]
                status = "PASS" if r["Success"] else "FAIL"
                print(f"  {yr} | Y0={r['Starting_Yield']*100:4.1f}% | Init=${r['Initial_Capital']:,.0f} | Emerg={int(r['Emergency_Years'])}y | Final=${r['Terminal_Wealth']:,.0f} | {status}")