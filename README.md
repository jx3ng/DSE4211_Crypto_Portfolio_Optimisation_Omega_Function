
# DSE4211 Group 14

# Omega Portfolio Optimisation Project

## Overview

This project investigates portfolio optimisation using the **Omega ratio framework**, with a focus on how the threshold parameter ( L ) shapes portfolio allocation, risk–return trade-offs, and diversification.

We compare:

* **Daily vs monthly optimisation**
* **Simple vs log returns**
* **Penalised vs unpenalised formulations**

Special attention is given to how **Bitcoin (BTC) and Ethereum (ETH)** enter optimal portfolios under different Omega regimes, and how regularisation improves stability.

---

## Research Question

> What is the impact of Bitcoin and Ethereum on optimal portfolio allocation, diversification, and tail-risk characteristics under Omega ratio optimisation across different threshold levels ( L )?

---

## Project Structure

```
├── data
│   ├── AGG.csv
│   ├── BTC.csv
│   ├── DBC.csv
│   ├── EFA.csv
│   ├── ETH.csv
│   ├── GLD.csv
│   ├── SPY.csv
│   ├── all_assets_daily_returns.csv
│   ├── all_assets_daily_simple_returns.csv
│   └── all_assets_daily_log_returns.csv
│
└── src
    ├── _1_data_preparation.ipynb
    ├── _2_optimisation_evaluation_functions.py
    ├── _3_best_L_evaluation_functions.py
    ├── _4.* (monthly optimisation experiments)
    ├── _5.* (daily optimisation experiments)
    ├── _6_comparisons.ipynb
    ├── _7_crypto_vs_nocrypto_helper.py
    │
    └── L_results/
```

---

## Assets

The portfolio includes both traditional and alternative assets:

* **Equities**: SPY (US), EFA (International)
* **Bonds**: AGG
* **Commodities**: GLD (Gold), DBC
* **Cryptocurrencies**: BTC (Bitcoin), ETH (Ethereum)

**Data source**: Yahoo Finance
**Period**: 12 March 2016 – 12 March 2026
**Frequency**: Daily closing prices

---

## Methodology

### 1. Omega Ratio Optimisation

The portfolio is constructed by maximising the Omega ratio:

[
\Omega(L) = \frac{E[(R - L)^+]}{E[(L - R)^+]}
]

where:

* ( L ): return threshold
* ( (R - L)^+ ): upside above threshold
* ( (L - R)^+ ): downside below threshold

This framework captures **skewness and tail behaviour**, unlike mean-variance optimisation.

**Constraints:**

* Long-only: ( 0 \leq w_i \leq 1 )
* Fully invested: ( \sum w_i = 1 )

---

### 2. Rolling Optimisation Framework

We implement a **walk-forward (no-lookahead) simulation**:

* Rolling training window: **3 years**
* Rebalancing frequency: **monthly (21 trading days)**
* At each rebalance:

  1. Optimise using past data only
  2. Fix weights for the next period
  3. Compute realised returns

This ensures realistic out-of-sample evaluation.

---

### 3. Experimental Design

#### Monthly Optimisation (on aggregated returns)

* `_4.1`: No penalty (baseline)
* `_4.2`: Weight penalties

  * Soft cap (discourage >40% allocation)
  * Ridge penalty ( \lambda \sum w_i^2 )
* `_4.3`: Tail-risk penalty (CVaR)
* `_4.4`: Log returns robustness check

#### Daily Optimisation (within training window)

* `_5.1`: No penalty
* `_5.2`: Ridge penalty

  * Controls concentration
  * Reduces sensitivity to extreme returns
* `_5.3`: Log returns robustness check

#### Comparison

* `_6_comparisons.ipynb`: Cross-experiment evaluation

---

### 4. Regularisation

To address instability in Omega optimisation:

* **Ridge (L2) penalty**:
  [
  \lambda \sum w_i^2
  ]
  → discourages concentration and stabilises solutions

* **CVaR penalty**:
  → reduces exposure to extreme downside risk

---

## Key Findings

* The Omega threshold ( L ) acts as a **tail-sensitivity parameter**:

  * Low ( L ): diversified portfolios
  * High ( L ): tail-seeking behaviour (crypto-heavy)

* **Cryptocurrencies (BTC, ETH)**:

  * Become increasingly dominant at higher ( L )
  * Driven by **positive skewness and fat tails**

* **Unpenalised optimisation**:

  * Produces unstable, concentrated portfolios
  * Often collapses into single-asset solutions

* **Ridge penalisation**:

  * Restores diversification
  * Produces smoother and more stable allocations
  * Improves economic interpretability

* **Daily vs Monthly optimisation**:

  * Daily: more sensitive to noise → prefers lower ( L )
  * Monthly: smoother distributions → supports higher ( L )

---

## How to Run

1. **Prepare data**

```
src/_1_data_preparation.ipynb
```

2. **Run experiments**

```
src/_4.*   # Monthly optimisation
src/_5.*   # Daily optimisation
```

3. **Compare results**

```
src/_6_comparisons.ipynb
```

---

## Outputs

All results are stored in:

```
src/L_results/
```

Includes:
* L-sensitivity analysis
* Portfolio weights
* Penalised vs unpenalised comparisons

---

## Notes

* Results are sensitive to:
  * Threshold ( L )
  * Data frequency
  * Regularisation strength

* Crypto assets strongly influence optimisation due to:
  * High volatility
  * Positive skewness
  * Fat tails

* **Regularisation is essential** for practical implementation

---

## Authors
DSE4211 Group 14
