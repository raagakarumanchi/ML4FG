"""Rebuild Figure 4 from aggregate scores and donor quantiles."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

METHODS = {
    "frozen_l2": ("Frozen scGPT", "#333333", "o"),
    "ffn_lora": ("FFN LoRA", "#007a59", "s"),
    "qv_lora": ("Q/V LoRA", "#0072b2", "D"),
    "layernorm": ("LayerNorm tuning", "#bf501e", "^"),
}
BUDGETS = (0, 5, 10, 20)
X = np.arange(len(BUDGETS))


def pooled_panel(ax, task, scores):
    rows = scores.loc[task]
    best = rows.groupby(level="budget").macro_f1_mean.max().loc[list(BUDGETS)]
    for offset, (key, (_, color, marker)) in zip(np.linspace(-0.21, 0.21, 4), METHODS.items()):
        s = rows.xs(key, level="method").loc[list(BUDGETS)]
        x, y = X + offset, s.macro_f1_mean.to_numpy()
        ax.plot(x, y, color=color, lw=0.86)
        ax.vlines(x[1:], s.macro_f1_min.iloc[1:], s.macro_f1_max.iloc[1:], color=color, lw=0.72)
        for bound in (s.macro_f1_min, s.macro_f1_max):
            ax.plot(x[1:], bound.iloc[1:], "_", ms=3.7, mew=0.8, color=color)
        ax.scatter(
            x,
            y,
            s=13,
            marker=marker,
            linewidth=0.86,
            edgecolor=color,
            facecolor=np.where(y == best, color, "white"),
            zorder=4,
        )
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.01))
    ax.margins(y=0.18)


def gain_panel(ax, task, gains):
    """Whiskers show the full range of changes across 18 held-out donors."""
    rows = gains.loc[task]
    low, high = rows.min_points.min(), rows.max_points.max()
    pad = max(0.75, (high - low) * 0.05)
    ax.set_ylim(low - pad, high + pad)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.axhline(0, color="#444444", lw=0.65, ls=(0, (3, 2)))
    for x in X[:-1] + 0.5:
        ax.axvline(x, color="#e3e3e3", lw=0.45)
    for offset, key in zip((-0.246, 0, 0.246), list(METHODS)[1:]):
        _, color, _ = METHODS[key]
        stats = []
        for budget in BUDGETS:
            row = rows.loc[budget, key]
            stats.append(
                {
                    "whislo": row.min_points,
                    "q1": row.q1_points,
                    "med": row.median_points,
                    "q3": row.q3_points,
                    "whishi": row.max_points,
                }
            )
        ax.bxp(
            stats,
            positions=X + offset,
            widths=0.168,
            manage_ticks=False,
            patch_artist=True,
            showfliers=False,
            capwidths=0.09,
            boxprops={"facecolor": mpl.colors.to_rgba(color, 0.25), "edgecolor": color, "lw": 0.8},
            medianprops={"color": "black", "lw": 0.85},
            whiskerprops={"color": color, "lw": 0.8},
            capprops={"color": color, "lw": 0.8},
        )


def plot(results):
    """Return the pooled macro-F1 and paired donor change panels."""
    index = ["task", "budget", "method"]
    scores = pd.read_csv(results / "metrics_summary.csv").set_index(index)
    gains = pd.read_csv(results / "donor_gain_summary.csv").set_index(index)
    with mpl.rc_context(
        {
            "font.family": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.6,
        }
    ):
        fig = Figure(figsize=(5.65, 2.38))
        axes, bottom = fig.subplots(2, 2)
        fig.subplots_adjust(
            left=0.109, right=0.99, top=0.81, bottom=0.15, wspace=0.193, hspace=0.16
        )
        for i, (task, title) in enumerate(
            [("B_4way", "A   B-cell subtypes"), ("CD4_5way", "B   CD4 T-cell states")]
        ):
            for ax in (axes[i], bottom[i]):
                ax.set_xticks(X, BUDGETS)
                ax.set_xlim(-0.47, len(X) - 0.53)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(length=2, width=0.6, pad=2)
                ax.grid(axis="y", color="#e1e1e1", linewidth=0.5)
                ax.set_axisbelow(True)
            axes[i].set_title(title, loc="left", pad=5, weight="bold", fontsize=9)
            axes[i].tick_params(axis="x", labelbottom=False, length=0)
            pooled_panel(axes[i], task, scores)
            gain_panel(bottom[i], task, gains)
        axes[0].set_ylabel("Macro-F1")
        bottom[0].set_ylabel("Δ macro-F1\n(points)")
        for ax in (axes[0], bottom[0]):
            ax.yaxis.set_label_coords(-0.145, 0.5)
        handles = [
            Line2D(
                [],
                [],
                marker=marker,
                label=label,
                color=color,
                ms=4.3,
                lw=1,
                markerfacecolor="white",
                markeredgewidth=0.9,
            )
            for label, color, marker in METHODS.values()
        ]
        fig.legend(
            handles=handles,
            ncols=4,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.536, 1.012),
            handlelength=1.65,
            handletextpad=0.44,
            columnspacing=1.35,
        )
        fig.text(0.544, 0.018, "Labeled Thai support donors", ha="center", fontsize=8.25)
    return fig


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "results/thai/subtype_adaptation"
    plot(folder).savefig("aida_subtype.png", dpi=600)
