# P-QRH+: Physical-Measure Rough Volatility & VaR Forecasting

Translating the asymmetric panic-kink geometry of the **Quadratic Rough Heston+ (QRH+)** option-pricing model (Bourgey, Noble, Petursson & Rosenbaum, 2026) from the risk-neutral measure ($\mathbb{Q}$) into a strictly causal, physical-measure ($\mathbb{P}$) realized-volatility and 1-day 99% Value-at-Risk (VaR) forecasting architecture.

Evaluated under an expanding walk-forward protocol with zero lookahead, SHA-256 frozen datasets, identical composite loss across all benchmarks, and a **zero-retune cross-market transfer** from NSE Nifty 50 to CBOE S&P 500.

---

## Key Empirical Findings

The flagship architecture — **P-QRH+ (`Model 4`, $k = 9$)** combining 3-horizon tempered rough Volterra kernels ($H = 0.0725$), a 12% denominator volatility floor, monthly leverage ($Z_m$), and an asymmetric QRH+ kink ($Z_0 = -0.75$, smile center $a_2 \le 1.25$) — achieves **statistically significant out-of-sample QLIKE gains over LHAR ($p < 0.02$) and passes 1-day 99% Causal FHS VaR backtests on both markets**:

### 1. NSE Nifty 50 — Strict OOS (1,712 Days: 2019-12-12 to 2026-11-13)
| Model (Identical Vol-MSE + 45·QLIKE Loss) | $k$ | Full OOS $R^2$ | Ex-2020 $R^2$ | RMSE | Mean QLIKE | DM-QLIKE vs. LHAR ($p$) | 1d FHS 99% VaR (Kupiec $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Same-Loss HAR-RV | 4 | 47.50% | 16.61% | 7.38% | -2.7817 | -1.08 (0.2807) | 27 hits / 1.58% (0.0269 FAIL) |
| Same-Loss LHAR (Benchmark) | 7 | 52.41% | **27.11%** | 7.02% | -2.7995 | Benchmark | 24 hits / 1.40% (0.1151 PASS) |
| **P-QRH+ Flagship (`a2 <= 1.25`)** | **9** | **59.61%** | 25.89% | **6.47%** | **-2.8166** | **+2.41 (0.0158 SIG)** | **25 hits / 1.46% (0.0733 PASS)** |
| P-QRH+ Free $Z_0$ (`a2 <= 1.25`) | 10 | 59.90% | 25.40% | 6.45% | -2.8160 | +2.14 (0.0325 SIG) | 25 hits / 1.46% (0.0733 PASS) |
| Super-20 Scaled Ablation | 20 | 58.02% | 24.55% | 6.60% | -2.8127 | +1.40 (0.1617) | 24 hits / 1.40% (0.1151 PASS) |

### 2. CBOE S&P 500 — Zero-Retune Transfer (1,758 Days: 2019-11-15 to 2026-11-13)
| Model (Identical Vol-MSE + 45·QLIKE Loss) | $k$ | Full OOS $R^2$ | Ex-2020 $R^2$ | RMSE | Mean QLIKE | DM-QLIKE vs. LHAR ($p$) | 1d FHS 99% VaR (Kupiec $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Same-Loss HAR-RV | 4 | 55.74% | 37.34% | 6.21% | -2.8709 | -1.33 (0.1824) | 27 hits / 1.54% (0.0363 FAIL) |
| Same-Loss LHAR (Benchmark) | 7 | 50.65% | 40.90% | 6.56% | -2.8768 | Benchmark | 22 hits / 1.25% (0.3079 PASS) |
| **P-QRH+ Flagship (`a2 <= 1.25`)** | **9** | **62.14%** | **47.99%** | **5.75%** | **-2.8941** | **+2.35 (0.0189 SIG)** | **24 hits / 1.37% (0.1448 PASS)** |
| P-QRH+ Free $Z_0$ (`a2 <= 1.25`) | 10 | 62.06% | 47.74% | 5.75% | -2.8931 | +2.14 (0.0322 SIG) | 24 hits / 1.37% (0.1448 PASS) |
| Super-20 Scaled Ablation | 20 | 61.39% | 46.99% | 5.80% | -2.8962 | +2.04 (0.0414 SIG) | 23 hits / 1.31% (0.2148 PASS) |

---

## Core Architecture

1. **Tempered Rough Volterra Kernels ($\alpha = H - 0.5 = -0.4275$):** Three causal exponentially tempered power-law kernels ($\lambda \in \{55, 14, 2.8\}$, shift $\delta = 0.20\,\Delta t$) extract daily, weekly, and monthly realized variance ($Y_d, Y_w, Y_m$) and a geometric variance blend ($Y_g = Y_d^{0.35} Y_w^{0.40} Y_m^{0.25}$) via vectorized causal BLAS matrix-vector products.
2. **Floored $Z$-Space Leverage (Solving the Low-Vol False-Alarm Trap):** Standardizing return stress by raw realized volatility causes harmless $-0.8\%$ pullbacks in 10% vol regimes to trigger false panic alarms. Adding a pre-specified 12% annualized volatility floor inside the denominator — $Z_i = x_i / \sqrt{Y_i/252 + 0.12^2/252}$ across daily, weekly, and monthly horizons — preserves self-normalizing crisis dynamics while muting calm-regime noise.
3. **Asymmetric QRH+ Multiplier:**
   $$M(Z_d, Z_w, Z_m) = 1 + a_1 (Z_d - a_2)^2 + \sum_{i \in \{d, w, m\}} b_i \max(0,\, Z_0 - Z_i)^{1.5}, \qquad Z_0 = -0.75,\; a_2 \in [0.05,\, 1.25]$$
4. **Unit-Cube Scaled Walk-Forward Optimization:** Every expanding window (`warmup = 750`, `rebal = 252`, `purge = 5` for 5-day Vol, `purge = 1` for 1-day VaR) maps parameter bounds onto $[0, 1]^k$ for well-conditioned `L-BFGS-B` optimization with an interior midpoint restart to prevent boundary trapping.

---

## Structural Robustness & Anti-Snooping Discipline

Matched ceteris paribus sensitivity sweeps confirm that P-QRH+'s edge is structural rather than a hyperparameter or loss-function artifact:
* **Hurst Roughness ($H \in [0.02,\, 0.15]$):** All 5/5 grid points significantly beat LHAR on both markets (Nifty DM-QLIKE $+2.25$ to $+2.43$; SPX $+2.24$ to $+2.41$).
* **Matched Composite Loss Weight ($w_{\text{QLIKE}} \in [0,\, 120]$):** Re-training LHAR on the matching loss weight at every grid point yields a flat plateau — all 6/6 points (including pure Vol-MSE, $w = 0$) pass at $p \le 0.030$ on both markets (Nifty $+2.17$ to $+2.41$; SPX $+2.19$ to $+2.40$).
* **Volatility Floor ($\sigma_{\text{floor}} \in [9\%,\, 20\%]$):** Every floor from 9% to 20% beats LHAR significantly on both markets. Although $\sigma_{\text{floor}} = 20\%$ yields even higher OOS metrics (Nifty Ex-2020 $27.73\%$, DM $+3.07$; SPX DM $+2.76$), the headline model remains **strictly frozen at the pre-specified 12% prior** to prevent test-set snooping.

### Documented Negative Results (Ablations)
* **Scalar `TSPL-UKF`:** Double-smoothed Volterra states ($p = 0.92$ vs. point-kink on Nifty).
* **Direct 3-Factor Markovian Lift UKF (No Volterra):** Unscaled sigma points suffered $\exp(h)$ Jensen blowup on Nifty overnight gaps (31.72% Full $R^2$).
* **20-Parameter Super-Model (`Super-20`):** Overfit Nifty despite lower in-sample loss (IS 63.82% vs. OOS 58.02%, losing significance vs. LHAR at $p = 0.162$), confirming that the 9-parameter structure provides effective implicit regularization.

---

## Reproducibility & Usage

```bash
pip install -r requirements.txt
jupyter notebook P-RV_research.ipynb 
```


## LimitationsUses 
* First 252 OOS VaR burn-in days draw historical FHS residuals from Window 1 parameters (strictly causal past day $t$, though pre-750 residuals are in-sample).
* LHAR retains a slight 1.22 pp edge in ultra-calm Ex-2020 Nifty (27.11% vs. 25.89%) under the frozen 12% floor.
## Reference
* Bourgey, F., Noble, E., Petursson, E., & Rosenbaum, M. (2026). The Quadratic Rough Heston+ Model for Short-Dated Options.