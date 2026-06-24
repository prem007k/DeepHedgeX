"""
reporting.py
------------
Automated benchmark reports and visualisations for DeepHedgeX.

Generates:
  - P&L distribution comparison plots (train + test)
  - VaR / CVaR comparison bar charts
  - A text-format benchmark summary table
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# P&L Distribution plots
# ---------------------------------------------------------------------------

def plot_pnl_distributions(
    dh_pnl_train: np.ndarray,
    bs_pnl_train: np.ndarray,
    dh_pnl_test: np.ndarray,
    bs_pnl_test: np.ndarray,
    save_path: str | None = None,
    alpha: float = 0.05,
) -> None:
    """
    Four-panel histogram comparing Deep Hedger vs Black-Scholes on train/test sets.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=False)
    fig.suptitle(
        "P&L Distributions: Deep Hedging vs. Black-Scholes Delta Hedging",
        fontsize=14, fontweight="bold"
    )

    datasets = [
        (dh_pnl_train, "Deep Hedger (Train)",        axes[0, 0], "#4C72B0"),
        (bs_pnl_train, "Black-Scholes (Train)",       axes[0, 1], "#DD8452"),
        (dh_pnl_test,  "Deep Hedger (Test)",          axes[1, 0], "#4C72B0"),
        (bs_pnl_test,  "Black-Scholes (Test)",        axes[1, 1], "#DD8452"),
    ]

    for pnl, title, ax, colour in datasets:
        var_val  = np.quantile(pnl, alpha)
        cvar_val = np.mean(pnl[pnl <= var_val])

        ax.hist(pnl, bins=50, color=colour, alpha=0.75, edgecolor="white", linewidth=0.4)
        ax.axvline(var_val,  color="crimson",   linestyle="--", linewidth=1.4,
                   label=f"VaR ({int((1-alpha)*100)}%): {var_val:,.0f}")
        ax.axvline(cvar_val, color="darkred",   linestyle=":",  linewidth=1.4,
                   label=f"CVaR ({int((1-alpha)*100)}%): {cvar_val:,.0f}")
        ax.axvline(np.mean(pnl), color="black", linestyle="-",  linewidth=1.2,
                   label=f"Mean: {np.mean(pnl):,.0f}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Terminal P&L")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_risk_comparison(
    dh_pnl: np.ndarray,
    bs_pnl: np.ndarray,
    save_path: str | None = None,
    alpha: float = 0.05,
) -> None:
    """
    Bar-chart comparison of key risk metrics on the test set.
    """
    metrics_labels = ["Mean PnL", f"VaR{int((1-alpha)*100)}", f"CVaR{int((1-alpha)*100)}", "Std Dev"]
    dh_vals = [
        np.mean(dh_pnl),
        np.quantile(dh_pnl, alpha),
        np.mean(dh_pnl[dh_pnl <= np.quantile(dh_pnl, alpha)]),
        np.std(dh_pnl),
    ]
    bs_vals = [
        np.mean(bs_pnl),
        np.quantile(bs_pnl, alpha),
        np.mean(bs_pnl[bs_pnl <= np.quantile(bs_pnl, alpha)]),
        np.std(bs_pnl),
    ]

    x   = np.arange(len(metrics_labels))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(x - w/2, dh_vals, w, label="Deep Hedger", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + w/2, bs_vals, w, label="Black-Scholes", color="#DD8452", alpha=0.85)

    ax.set_title("Risk Metric Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.8)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -10),
            textcoords="offset points",
            ha="center", fontsize=7,
        )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def print_benchmark_report(metrics_list: list[dict]) -> None:
    """
    Pretty-print a side-by-side benchmark report from a list of metric dicts
    (as returned by metrics.summary_table).
    """
    if not metrics_list:
        return

    keys = [k for k in metrics_list[0] if k != "Strategy"]
    strategies = [m["Strategy"] for m in metrics_list]
    col_w = max(20, max(len(s) for s in strategies) + 2)
    label_w = 18

    header = f"{'Metric':<{label_w}}" + "".join(f"{s:>{col_w}}" for s in strategies)
    sep    = "─" * len(header)
    print(f"\n{'DeepHedgeX — Benchmark Report':^{len(header)}}")
    print(sep)
    print(header)
    print(sep)
    for k in keys:
        row = f"{k:<{label_w}}"
        for m in metrics_list:
            val = m.get(k, "N/A")
            row += f"{str(val):>{col_w}}"
        print(row)
    print(sep)
