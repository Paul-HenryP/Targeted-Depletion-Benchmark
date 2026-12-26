"""
Targeted Depletion Benchmark (TDB) - Analytical & Monte Carlo Verification
Generates Tables 1, 2, and 3 under the exact log-normal specification in Section 3.1.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

# --- BASE PARAMETERS ---
C_ANNUAL = 40_000          # Annual real retirement consumption ($)
R_DEC = 0.04               # Real return during decumulation
T_DEC = 30                 # Retirement horizon (ages 65 to 95)
LAMBDA_BUFFER = 1.10       # Sequence risk safety buffer
P_INS = 50_000             # Deferred income annuity premium ($)

BASE_ANNUITY = C_ANNUAL * (1 - (1 + R_DEC) ** (-T_DEC)) / R_DEC
TARGET_WEALTH = BASE_ANNUITY * LAMBDA_BUFFER + P_INS  # $810,849 (exact)

COASTING_YEARS = 35
ANNUAL_SAVINGS_REF = 15_000
BASE_MU = 0.07             # Arithmetic expected real return
BASE_SIGMA = 0.15          # Log-return annualized volatility


def analytical_tdb(target_w: float, years: int, mu: float, sigma: float, confidence: float) -> float:
    """Exact closed-form TDB under W_T = W_0 * exp(sum r_t), r_t ~ N(ln(1+mu) - 0.5*sigma^2, sigma^2)."""
    mu_g = np.log(1.0 + mu) - 0.5 * (sigma ** 2)
    z = norm.ppf(confidence)
    return float(target_w * np.exp(-years * mu_g + z * sigma * np.sqrt(years)))


def monte_carlo_tdb(
    target_w: float, years: int, mu: float, sigma: float,
    confidence: float, trials: int = 200_000, seed: int = 42
) -> float:
    """Monte Carlo verification of the exact log-normal process using common random numbers."""
    rng = np.random.default_rng(seed)
    mu_g = np.log(1.0 + mu) - 0.5 * (sigma ** 2)
    log_returns = rng.normal(mu_g, sigma, size=(trials, years))
    growth_factors = np.exp(log_returns.sum(axis=1))
    quantile_growth = np.quantile(growth_factors, 1.0 - confidence)
    return float(target_w / quantile_growth)


if __name__ == "__main__":
    print(f"Derived Baseline Terminal Wealth W_ret = ${TARGET_WEALTH:,.2f}\n")

    # ==========================================
    # TABLE 1: Confidence Level Sensitivity
    # ==========================================
    rows_t1 = []
    for conf in [0.50, 0.70, 0.80, 0.90, 0.95]:
        w_exact = analytical_tdb(TARGET_WEALTH, COASTING_YEARS, BASE_MU, BASE_SIGMA, conf)
        w_mc = monte_carlo_tdb(TARGET_WEALTH, COASTING_YEARS, BASE_MU, BASE_SIGMA, conf)
        rows_t1.append({
            "Confidence Level": f"{conf * 100:.0f}%",
            "Analytical W_TDB*": f"${w_exact:,.0f}",
            "MC Verification": f"${w_mc:,.0f}",
            "Zero-Return Savings Equiv. ($15k/yr)": f"{w_exact / ANNUAL_SAVINGS_REF:.1f} yrs",
        })
    print("=== TABLE 1: Confidence Level Sensitivity (mu=7.0%, sigma=15.0%) ===")
    print(pd.DataFrame(rows_t1).to_string(index=False), "\n")

    # ==========================================
    # TABLE 2: Pure Volatility Isolation (Constant mu = 7.0%)
    # ==========================================
    rows_t2 = []
    for sigma, label in [(0.05, "Low (5%)"), (0.10, "Moderate (10%)"),
                         (0.15, "Standard (15%)"), (0.20, "High (20%)")]:
        w_exact = analytical_tdb(TARGET_WEALTH, COASTING_YEARS, BASE_MU, sigma, 0.90)
        rows_t2.append({
            "Volatility Profile (sigma)": label,
            "Required W_TDB* (90% Conf)": f"${w_exact:,.0f}",
        })
    print("=== TABLE 2: Pure Geometric Penalty of Variance (Constant mu=7.0%) ===")
    print(pd.DataFrame(rows_t2).to_string(index=False), "\n")

    # ==========================================
    # TABLE 3: Realistic Trade-off Frontier (90% Confidence)
    # ==========================================
    benchmarks = [
        ("100/0 Equity", 0.070, 0.150),
        ("80/20 Aggressive", 0.065, 0.120),
        ("60/40 Moderate", 0.055, 0.090),
        ("40/60 Conservative", 0.045, 0.070),
    ]
    rows_t3 = []
    for name, mu, sigma in benchmarks:
        w_exact = analytical_tdb(TARGET_WEALTH, COASTING_YEARS, mu, sigma, 0.90)
        rows_t3.append({
            "Portfolio Benchmark": name,
            "Expected mu": f"{mu * 100:.1f}%",
            "Volatility (sigma)": f"{sigma * 100:.1f}%",
            "Required W_TDB* (90% Conf)": f"${w_exact:,.0f}",
        })
    print("=== TABLE 3: Realistic Accumulation Frontier (90% Confidence) ===")
    print(pd.DataFrame(rows_t3).to_string(index=False))