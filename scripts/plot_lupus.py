"""Plot lupus classification scores on the 20 held-out Asian donors."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure

RESULTS = Path(__file__).resolve().parents[1] / "results" / "lupus"
METHODS = {
    "Frozen LR · 24 cells / 256 tokens": "Frozen scGPT + fitted classifier",
    "Q/V LoRA": "Attention LoRA (Q/V) + fixed classifier",
    "FFN LoRA": "Feed-forward LoRA + fixed classifier",
    "LayerNorm": "LayerNorm tuning + fixed classifier",
}
BUDGETS = (0, 1, 5, 20)
METRICS = ("macro_f1", "auroc")
INK, GUIDE = "#23303A", "#DCE0E2"


def summarize():
    """Group the fitted classifier and its three encoder updates by support size."""
    observed = defaultdict(dict)
    with (RESULTS / "metrics_by_draw.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] != "target_query" or row["method"] not in METHODS:
                continue
            key = row["method"], int(row["budget"])
            draw = int(row["draw"])
            if int(row["donors"]) != 20 or float(row["threshold"]) != 0.5 or draw in observed[key]:
                raise ValueError(f"Unexpected score for {key}, draw {draw}")
            observed[key][draw] = tuple(float(row[m]) for m in METRICS)

    if set(observed) != {(name, b) for name in METHODS for b in BUDGETS}:
        raise ValueError("Missing or unexpected method and budget")
    scores = {}
    for (name, budget), draws in observed.items():
        if set(draws) != ({-1} if budget == 0 else {0, 1, 2}):
            raise ValueError(f"Unexpected support draws for {name}, {budget}")
        for metric, values in zip(METRICS, zip(*draws.values())):
            scores[name, budget, metric] = (mean(values), min(values), max(values))
    return scores


def render():
    scores = summarize()
    family = "Arial" if "Arial" in font_manager.get_font_names() else "DejaVu Sans"
    rcParams.update({"font.family": family, "font.size": 9, "text.color": INK})
    width, height = 7.05, 2.75
    fig = Figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    model_x, first_col, pitch = 0.055, 1.76, 1.32
    track_width, scale_min, scale_max = 0.79, 0.84, 1.00
    body_top, row_height = 0.54, 0.425
    body_bottom = body_top + len(METHODS) * row_height
    metric_styles = {"macro_f1": ("o", "#694875", -0.084), "auroc": ("D", "#12685D", 0.084)}

    def label(x, y, value, **style):
        ax.text(x, y, value, va="center", **style)

    def scale(x, value):
        return x + track_width * (value - scale_min) / (scale_max - scale_min)

    def marker(x, y, symbol, color, filled):
        ax.plot(
            x,
            y,
            marker=symbol,
            markersize=4.4,
            linestyle="none",
            markeredgewidth=0.9,
            markeredgecolor=color,
            markerfacecolor=color if filled else "white",
            zorder=4,
        )

    if any(lo < scale_min or hi > scale_max for _, lo, hi in scores.values()):
        raise ValueError("A draw falls outside the common score scale.")

    label(
        (first_col + width) / 2,
        0.12,
        "Labeled Asian support donors",
        ha="center",
        weight="bold",
        fontsize=10,
    )
    label(model_x, 0.38, "Model and classifier", weight="bold", fontsize=9.5)
    for idx, display in enumerate(METHODS.values()):
        y = body_top + (idx + 0.5) * row_height
        label(model_x, y, display.replace(" + ", "\n+ "), fontsize=9.4, linespacing=1.02)
    for row in range(len(METHODS) + 1):
        outer = row in (0, len(METHODS))
        ax.hlines(
            body_top + row * row_height,
            model_x,
            width - 0.035,
            linewidth=0.65 if outer else 0.45,
            color="#919B9E" if outer else GUIDE,
        )

    for col, budget in enumerate(BUDGETS):
        start = first_col + col * pitch
        number_x = start + 1.19
        label(start + 0.56, 0.38, str(budget), ha="center", weight="bold", fontsize=10)
        for tick in (0.85, 0.90, 0.95, 1.00):
            x = scale(start, tick)
            ax.vlines(x, body_top, body_bottom, color="#E5E8E8", linewidth=0.5, zorder=0)
            if tick in (0.85, 1.00):
                label(
                    x, body_bottom + 0.11, f"{tick:.2f}", ha="center", fontsize=7.6, color="#52626A"
                )
        for field, (symbol, color, offset) in metric_styles.items():
            best = max(scores[n, budget, field][0] for n in METHODS)
            for idx, name in enumerate(METHODS):
                y = body_top + (idx + 0.5) * row_height + offset
                value, lo, hi = scores[name, budget, field]
                if hi > lo:
                    ax.plot(
                        [scale(start, lo), scale(start, hi)],
                        [y, y],
                        lw=3.7,
                        color=color,
                        alpha=0.33,
                        solid_capstyle="butt",
                        zorder=2,
                    )
                marker(
                    scale(start, value),
                    y,
                    symbol,
                    color,
                    isclose(value, best, abs_tol=1e-12, rel_tol=0),
                )
                label(number_x, y, f"{value:.3f}", ha="right", color=color, fontsize=8.8)

    legend_y = 2.60
    for x, field, title in ((0.12, "macro_f1", "Macro-F1"), (1.17, "auroc", "AUROC")):
        symbol, color, _ = metric_styles[field]
        marker(x, legend_y, symbol, color, False)
        label(x + 0.105, legend_y, title, fontsize=9)
    ax.plot(
        [2.16, 2.40], [legend_y, legend_y], color=INK, alpha=0.34, lw=3.7, solid_capstyle="butt"
    )
    label(2.48, legend_y, "Draw range", fontsize=9)
    marker(3.68, legend_y, "o", INK, True)
    label(3.79, legend_y, "Highest mean at each budget (including ties)", fontsize=9)
    fig.savefig(RESULTS / "fixed_24_methods.png", dpi=600, facecolor="white")


if __name__ == "__main__":
    render()
