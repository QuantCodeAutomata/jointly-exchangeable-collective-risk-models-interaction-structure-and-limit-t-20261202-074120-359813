"""Static P-P and Q-Q plot generation (matplotlib, saved as PNG)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pp_qq(pp_qq: dict, title: str, out_path: str) -> None:
    """Side-by-side P-P and Q-Q plot, abscissa = finite (empirical)
    distribution, ordinate = asymptotic distribution (Sec. 5.2 convention)."""
    fig, (ax_pp, ax_qq) = plt.subplots(1, 2, figsize=(9, 4.2))

    ax_pp.scatter(pp_qq["pp_x"], pp_qq["pp_y"], s=6, alpha=0.6)
    lims = [0.0, 1.0]
    ax_pp.plot(lims, lims, color="black", linewidth=1, linestyle="--")
    ax_pp.set_xlim(lims)
    ax_pp.set_ylim(lims)
    ax_pp.set_xlabel("Finite distribution")
    ax_pp.set_ylabel("Asymptotic distribution")
    ax_pp.set_title("P-P plot")

    ax_qq.scatter(pp_qq["qq_x"], pp_qq["qq_y"], s=6, alpha=0.6)
    lo = min(pp_qq["qq_x"].min(), pp_qq["qq_y"].min())
    hi = max(pp_qq["qq_x"].max(), pp_qq["qq_y"].max())
    ax_qq.plot([lo, hi], [lo, hi], color="black", linewidth=1, linestyle="--")
    ax_qq.set_xlabel("Finite distribution")
    ax_qq.set_ylabel("Asymptotic distribution")
    ax_qq.set_title("Q-Q plot")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_quantile_bars(table, levels, title: str, out_path: str) -> None:
    """Bar chart of quantile differences from the median per case (Sec. 5.3)."""
    cases = list(table.index)
    diff_cols = [f"q_{lvl}_minus_median" for lvl in levels[1:]]
    x = np.arange(len(cases))
    width = 0.8 / max(len(diff_cols), 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, col in enumerate(diff_cols):
        ax.bar(x + i * width, table[col].to_numpy(dtype=float), width, label=col)
    ax.set_xticks(x + width * (len(diff_cols) - 1) / 2)
    ax.set_xticklabels(cases, rotation=20, ha="right")
    ax.set_ylabel("Quantile minus median")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
