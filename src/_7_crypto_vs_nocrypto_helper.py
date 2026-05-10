from scipy.stats import ttest_ind, skew, kurtosis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_full_comparison(result_all, result_no_crypto):
    print("\n" + "="*60)
    print("PORTFOLIO COMPARISON RESULTS")
    print("="*60)

    # =========================
    # Prepare data
    # =========================
    r1 = result_all["returns"].copy()
    r2 = result_no_crypto["returns"].copy()
    r1["date"] = pd.to_datetime(r1["date"])
    r2["date"] = pd.to_datetime(r2["date"])
    r1 = r1.sort_values("date")
    r2 = r2.sort_values("date")
    # Align dates 
    merged = pd.merge(r1, r2, on="date", suffixes=("_all", "_no_crypto"))
    r_all = merged["portfolio_return_all"]
    r_no = merged["portfolio_return_no_crypto"]
    eq_all = (1 + r_all).cumprod()
    eq_no = (1 + r_no).cumprod()
    dd_all = eq_all / eq_all.cummax() - 1
    dd_no = eq_no / eq_no.cummax() - 1

    # =========================
    # 1. Performance metrics
    # =========================
    def summarise(r, eq):
        return {
            "mean_return": r.mean(),
            "volatility": r.std(),
            "sharpe": r.mean() / (r.std() + 1e-8),
            "max_drawdown": (eq / eq.cummax() - 1).min(),
            "total_return": eq.iloc[-1] - 1,
            "skewness": skew(r),
            "kurtosis": kurtosis(r, fisher=False)
        }
    summary = pd.DataFrame([
        summarise(r_all, eq_all),
        summarise(r_no, eq_no)
    ], index=["All Assets", "No Crypto"])
    print("\n--- PERFORMANCE METRICS ---")
    print(summary.round(4))

    # =========================
    # 2. Statistical test
    # =========================
    t_stat, p_val = ttest_ind(r_all, r_no, equal_var=False)
    print("\n--- STATISTICAL TEST ---")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"p-value     : {p_val:.4f}")

    # =========================
    # 3. Equity curve
    # =========================
    plt.figure(figsize=(10,5))
    plt.plot(merged["date"], eq_all, label="All Assets")
    plt.plot(merged["date"], eq_no, linestyle="--", label="No Crypto")
    plt.title("Equity Curve Comparison")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.grid()
    plt.show()

    # =========================
    # 4. Drawdown comparison
    # =========================
    plt.figure(figsize=(10,5))
    plt.plot(merged["date"], dd_all, label="All Assets")
    plt.plot(merged["date"], dd_no, linestyle="--", label="No Crypto")
    plt.title("Drawdown Comparison")
    plt.legend()
    plt.grid()
    plt.show()

    # =========================
    # 5. Rolling Sharpe
    # =========================
    def rolling_sharpe(r, window=21):
        return r.rolling(window).mean() / (r.rolling(window).std() + 1e-8)
    rs_all = rolling_sharpe(r_all)
    rs_no = rolling_sharpe(r_no)
    plt.figure(figsize=(10,5))
    plt.plot(merged["date"], rs_all, label="All Assets")
    plt.plot(merged["date"], rs_no, linestyle="--", label="No Crypto")
    plt.title("Rolling Sharpe Ratio")
    plt.legend()
    plt.grid()
    plt.show()

    # =========================
    # 6. Return distribution
    # =========================
    plt.figure(figsize=(10,5))
    plt.hist(r_all, bins=40, alpha=0.5, label="All Assets")
    plt.hist(r_no, bins=40, alpha=0.5, label="No Crypto")
    plt.title("Return Distribution Comparison")
    plt.legend()
    plt.grid()
    plt.show()

    # =========================
    # 7. Downside risk
    # =========================
    def downside(r):
        return {
            "downside_mean": r[r < 0].mean(),
            "downside_vol": r[r < 0].std(),
            "VaR_5%": np.percentile(r, 5),
            "CVaR_5%": r[r <= np.percentile(r, 5)].mean()
        }
    downside_df = pd.DataFrame([
        downside(r_all),
        downside(r_no)
    ], index=["All Assets", "No Crypto"])
    print("\n--- DOWNSIDE RISK ---")
    print(downside_df.round(4))

    # =========================
    # 8. Bar chart
    # =========================
    summary_plot = summary[["mean_return", "volatility", "sharpe", "max_drawdown"]]
    colors = ["#C6DBEF", "#9ECAE1", "#6BAED6", "#2171B5"]
    ax = summary_plot.plot(
        kind="bar",
        figsize=(10,5),
        color=colors,
        width=0.75
    )
    plt.title("Performance Comparison", fontsize=14)
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.legend(title="Metric", frameon=False)
    plt.tight_layout()
    plt.show()

    # =========================
    # 9. Crypto exposure 
    # =========================
    weights = result_all["weights"].copy()
    weights["date"] = pd.to_datetime(weights["date"])
    if "BTC" in weights.columns and "ETH" in weights.columns:
        weights["crypto"] = weights[["BTC", "ETH"]].sum(axis=1)
        print("\n--- CRYPTO EXPOSURE ---")
        print(weights["crypto"].describe())
        plt.figure(figsize=(10,4))
        plt.plot(weights["date"], weights["crypto"])
        plt.title("Crypto Exposure Over Time")
        plt.grid()
        plt.show()
    return summary