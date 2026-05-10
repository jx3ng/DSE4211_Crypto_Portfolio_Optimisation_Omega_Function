import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# A. PERFORMANCE / L-SENSITIVITY
# ============================================================
def compute_l_sensitivity_metrics(comparison, smooth_window=3, drop_pct=0.10):
    comparison = comparison.sort_values("L").reset_index(drop=True)
    comparison_smooth = comparison.copy()
    metrics = ["mean_return", "volatility", "sharpe"]
    for m in metrics:
        if m in comparison.columns:
            comparison_smooth[m] = comparison[m].rolling(
                smooth_window, min_periods=1
            ).mean()
    # Optimal L
    opt_idx = comparison["sharpe"].idxmax()
    opt_L = comparison.loc[opt_idx, "L"]
    # Breakdown L
    max_sharpe = comparison["sharpe"].max()
    threshold = (1 - drop_pct) * max_sharpe
    after_opt = comparison.loc[opt_idx + 1:]
    below = after_opt[after_opt["sharpe"] < threshold]
    break_L = below["L"].iloc[0] if not below.empty else np.nan
    # Stable region
    sharpe_q = comparison["sharpe"].quantile(0.75)
    dd_q = comparison["max_drawdown"].quantile(0.25)
    stable = comparison[
        (comparison["sharpe"] >= sharpe_q) &
        (comparison["max_drawdown"] >= dd_q)
    ]
    stable_min = stable["L"].min() if not stable.empty else np.nan
    stable_max = stable["L"].max() if not stable.empty else np.nan
    return {
        "comparison": comparison,
        "comparison_smooth": comparison_smooth,
        "opt_L": opt_L,
        "break_L": break_L,
        "stable_min": stable_min,
        "stable_max": stable_max
    }

# ============================================================
# B. ALLOCATION
# ============================================================
def compute_allocation_metrics(weights_df, assets):
    df = weights_df.copy()
    mean_weights = (
        weights_df.groupby("L")[assets]
        .mean()
        .reset_index()
        .sort_values("L")
        )
    df["crypto_total"] = df["BTC"] + df["ETH"]
    crypto_summary = (
        df.groupby("L")["crypto_total"]
        .agg(["mean", "std"])
        .reset_index()
    )
    std_weights = df.groupby("L")[assets].std()
    return {
        "mean_weights": mean_weights,
        "crypto_summary": crypto_summary,
        "std_weights": std_weights
    }


# ============================================================
# C. DIVERSIFICATION + TURNOVER
# ============================================================
def compute_diversification_metrics(weights_df, assets):
    df = weights_df.copy()
    df["hhi"] = (df[assets] ** 2).sum(axis=1)
    df["effective_n"] = 1 / df["hhi"]
    hhi_summary = df.groupby("L")["hhi"].agg(["mean", "std"]).reset_index()
    eff_n_summary = df.groupby("L")["effective_n"].agg(["mean", "std"]).reset_index()
    turnover_list = []
    for L_val, group in df.groupby("L"):
        group = group.sort_values("date")
        turnover = group[assets].diff().abs().sum(axis=1)
        turnover_list.append(pd.DataFrame({
            "L": L_val,
            "turnover": turnover
        }))
    turnover_df = pd.concat(turnover_list)
    turnover_summary = (
        turnover_df
        .groupby("L")["turnover"]
        .agg(["mean", "std"])
        .reset_index()
    )
    return {
        "hhi_summary": hhi_summary,
        "eff_n_summary": eff_n_summary,
        "turnover_summary": turnover_summary
    }

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================
def set_ylim_from_zero(ax, series):
    ymin = min(0, series.min() * 0.95)
    ymax = series.max() * 1.05
    ax.set_ylim(ymin, ymax)

def plot_sharpe_sensitivity(metrics):
    comp = metrics["comparison"]
    opt_L = metrics["opt_L"]
    break_L = metrics["break_L"]
    stable_min = metrics["stable_min"]
    stable_max = metrics["stable_max"]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    ax.plot(comp["L"], comp["sharpe"], linewidth=2, label="Sharpe Ratio")
    # Stable region
    if not np.isnan(stable_min):
        ax.axvspan(
            stable_min,
            stable_max,
            alpha=0.15,
            label="Stable Region"
        )
    # Optimal L
    ax.axvline(
        opt_L,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label=f"Optimal L = {opt_L:.4f}"
    )
    # Breakdown L
    #if not np.isnan(break_L):
    #    ax.axvline(
    #        break_L,
    #        linestyle="--",
    #        color="red",
    #        linewidth=1.5,
    #        label=f"Breakdown L = {break_L:.4f}"
    #    )
    ax.set_title("Omega Threshold (L) vs Sharpe Ratio", fontsize=14)
    ax.set_xlabel("Omega Threshold (L)")
    ax.set_ylabel("Sharpe Ratio")
    set_ylim_from_zero(ax, comp["sharpe"])
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_l_analysis(metrics):
    comp = metrics["comparison"]
    comp_smooth = metrics["comparison_smooth"]
    opt_L = metrics["opt_L"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120)
    # Mean return
    axes[0].plot(comp_smooth["L"], comp_smooth["mean_return"], linewidth=2)
    axes[0].set_title("Mean Return vs L")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("Mean Return")
    axes[0].grid(alpha=0.3)
    # Risk-return
    axes[1].plot(comp_smooth["volatility"], comp_smooth["mean_return"], linewidth=2)
    axes[1].set_title("Risk–Return Trade-off")
    axes[1].set_xlabel("Volatility")
    axes[1].set_ylabel("Mean Return")
    axes[1].grid(alpha=0.3)
    # Sharpe
    axes[2].plot(comp["L"], comp["sharpe"], linewidth=2, label="Sharpe Ratio")
    set_ylim_from_zero(axes[2], comp["sharpe"])
    axes[2].axvline(opt_L, linestyle="--", color="black", label="Optimal L")
    axes[2].set_title("Sharpe vs L")
    axes[2].set_xlabel("L")
    axes[2].set_ylabel("Sharpe Ratio")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    plt.tight_layout()
    plt.show()
    plot_sharpe_sensitivity(metrics)


def plot_allocation(metrics, assets):
    mean_weights = metrics["mean_weights"]
    crypto = metrics["crypto_summary"]
    std_weights = metrics["std_weights"]
    # --- Mean weights ---
    plt.figure(figsize=(12, 6), dpi=120)
    for a in assets:
        plt.plot(mean_weights["L"], mean_weights[a], label=a, linewidth=2)
    plt.title("Portfolio Weights vs Omega Threshold (L)")
    plt.xlabel("L")
    plt.ylabel("Average Weight")
    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    # --- Crypto exposure ---
    plt.figure(figsize=(10, 6), dpi=120)
    plt.plot(crypto["L"], crypto["mean"], label="Crypto Exposure (BTC + ETH)", linewidth=2)
    set_ylim_from_zero(plt.gca(), crypto["mean"])
    plt.fill_between(
        crypto["L"],
        crypto["mean"] - crypto["std"],
        crypto["mean"] + crypto["std"],
        alpha=0.2
    )
    plt.title("Crypto Exposure vs Omega Threshold (L)")
    plt.xlabel("L")
    plt.ylabel("Portfolio Weight")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    # --- Weight volatility ---
    plt.figure(figsize=(12, 6), dpi=120)
    for a in assets:
        plt.plot(std_weights.index, std_weights[a], label=a, linewidth=2)
    plt.title("Weight Volatility vs L")
    plt.xlabel("L")
    plt.ylabel("Standard Deviation of Weights")
    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_diversification(metrics):
    hhi = metrics["hhi_summary"]
    eff = metrics["eff_n_summary"]
    turnover = metrics["turnover_summary"]
    # HHI
    plt.figure(figsize=(10, 6), dpi=120)
    plt.plot(hhi["L"], hhi["mean"], linewidth=2, label="HHI")
    set_ylim_from_zero(plt.gca(), hhi["mean"])
    plt.fill_between(
        hhi["L"],
        hhi["mean"] - hhi["std"],
        hhi["mean"] + hhi["std"],
        alpha=0.2
    )
    plt.title("Portfolio Concentration (HHI) vs L")
    plt.xlabel("L")
    plt.ylabel("HHI (higher = more concentrated)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    # Effective number of assets
    plt.figure(figsize=(10, 6), dpi=120)
    plt.plot(eff["L"], eff["mean"], linewidth=2, label="Effective # Assets")
    plt.fill_between(
        eff["L"],
        eff["mean"] - eff["std"],
        eff["mean"] + eff["std"],
        alpha=0.2
    )
    plt.title("Effective Number of Assets vs L")
    plt.xlabel("L")
    plt.ylabel("Effective Number of Assets")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    # Turnover
    plt.figure(figsize=(10, 6), dpi=120)
    set_ylim_from_zero(plt.gca(), turnover["mean"])
    plt.plot(turnover["L"], turnover["mean"], linewidth=2, label="Turnover")
    plt.fill_between(
        turnover["L"],
        turnover["mean"] - turnover["std"],
        turnover["mean"] + turnover["std"],
        alpha=0.2
    )
    plt.title("Portfolio Turnover vs L")
    plt.xlabel("L")
    plt.ylabel("Turnover")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# MASTER FUNCTION
# ============================================================
def evaluate_strategy(comparison_df, weights_df, assets, plot=True, print_tables=True):
    results = {
        "l_metrics": compute_l_sensitivity_metrics(comparison_df),
        "allocation": compute_allocation_metrics(weights_df, assets),
        "diversification": compute_diversification_metrics(weights_df, assets)
    }
    if print_tables:
        print("\n==================== L-SENSITIVITY (TOP SHARPE) ====================")
        l_comp = results["l_metrics"]["comparison"]
        print(
            l_comp.sort_values("sharpe", ascending=False)
            .round(4)
            .head(10)
            .to_string(index=False)
        )
        print("\n==================== L-SENSITIVITY (SORTED BY L) ====================")
        print(
            l_comp.sort_values("L")
            .round(4)
            .to_string(index=False)
        )
        print("\n==================== OPTIMAL / STABLE L ====================")
        print(f"Optimal L: {results['l_metrics']['opt_L']:.6f}")
        print(f"Breakdown L: {results['l_metrics']['break_L']}")
        print(
            f"Stable L range: {results['l_metrics']['stable_min']} - {results['l_metrics']['stable_max']}"
        )
        print("\n==================== MEAN WEIGHTS BY L ====================")
        print(results["allocation"]["mean_weights"].round(4).to_string())
        print("\n==================== CRYPTO EXPOSURE ====================")
        print(results["allocation"]["crypto_summary"].round(4).to_string())
        print("\n==================== HHI SUMMARY ====================")
        print(results["diversification"]["hhi_summary"].round(4).to_string())
        print("\n==================== EFFECTIVE NUMBER OF ASSETS ====================")
        print(results["diversification"]["eff_n_summary"].round(4).to_string())
        print("\n==================== TURNOVER SUMMARY ====================")
        print(results["diversification"]["turnover_summary"].round(4).to_string())
    # =========================
    # PLOTS
    # =========================
    if plot:
        plot_l_analysis(results["l_metrics"])
        plot_allocation(results["allocation"], assets)
        plot_diversification(results["diversification"])
    return results