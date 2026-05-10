import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 1. WEIGHTS ANALYSIS
# =========================================================
def analyse_weights(weights_df, title=""):
    weights = weights_df.copy()
    weights["date"] = pd.to_datetime(weights["date"])
    weights = weights.sort_values("date")
    asset_cols = weights.columns.drop("date")
    crypto_assets = [c for c in ["BTC", "ETH"] if c in weights.columns]
    if len(crypto_assets) > 0:
        weights["crypto"] = weights[crypto_assets].sum(axis=1)
    plt.figure(figsize=(14, 5))
    for col in asset_cols:
        if col in ["BTC", "ETH"]:
            plt.plot(weights["date"], weights[col], label=col)
    if "crypto" in weights.columns:
        plt.plot(weights["date"], weights["crypto"], label="Crypto", linestyle="--")
    plt.title(title + " Weight Dynamics")
    plt.legend()
    plt.grid()
    plt.show()

    # Summary stats
    print("\n=== Summary Stats ===")
    cols_to_show = [c for c in ["BTC", "ETH", "crypto"] if c in weights.columns]
    if len(cols_to_show) > 0:
        print(weights[cols_to_show].describe())

    # Persistence
    print("\n=== Persistence ===")
    for col in asset_cols:
        print(f"{col}: {weights[col].autocorr():.4f}")

    # Turnover
    print("\n=== Turnover ===")
    print(weights[asset_cols].diff().abs().mean())

    # Concentration (HHI)
    w = weights[asset_cols]
    weights["HHI"] = (w ** 2).sum(axis=1)
    plt.figure(figsize=(10, 4))
    plt.plot(weights["date"], weights["HHI"])
    plt.title(title + " Concentration (HHI)")
    plt.grid()
    plt.show()
    print("\nHHI summary:")
    print(weights["HHI"].describe())
    return weights


# =========================================================
# 2. WEIGHT DIAGNOSTICS
# =========================================================
def plot_weight_diagnostics(result, title=""):
    weights = result["weights"].copy()
    weights["date"] = pd.to_datetime(weights["date"])
    weights = weights.sort_values("date")
    asset_cols = weights.columns.drop("date")

    # turnover
    turnover = weights[asset_cols].diff().abs().sum().sum()
    print("\n=== Total Turnover ===")
    print(turnover)

    # weight evolution
    plt.figure(figsize=(12, 5))
    weights.set_index("date")[asset_cols].plot(ax=plt.gca())
    plt.title(f"{title} Portfolio Weights Over Time")
    plt.ylabel("Weight")
    plt.grid()
    plt.show()
    return weights

# =========================================================
# 3. RETURN DIAGNOSTICS
# =========================================================
def plot_return_diagnostics(result, title=""):
    r = result["returns"].copy()
    r["date"] = pd.to_datetime(r["date"])
    r = r.sort_values("date")

    # equity curve
    equity = (1 + r["portfolio_return"]).cumprod()
    plt.figure(figsize=(10, 4))
    plt.plot(r["date"], equity)
    plt.title(f"{title} Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Wealth (Growth of $1)")
    plt.grid()
    plt.show()

    # raw returns
    plt.figure(figsize=(10, 4))
    plt.plot(r["date"], r["portfolio_return"])
    plt.axhline(0, color="black", linewidth=1)
    plt.title(f"{title} Returns")
    plt.grid()
    plt.show()

    # rolling performance
    rolling = r["portfolio_return"].rolling(21).mean()
    plt.figure(figsize=(10, 4))
    plt.plot(r["date"], rolling)
    plt.axhline(0, color="black", linewidth=1)
    plt.title(f"{title} 21-day Rolling Return")
    plt.grid()
    plt.show()
    return r