"""Aggregate matched AIDA subtype runs without exporting individual donor scores."""

from itertools import product

import numpy as np
import pandas as pd

TASKS = {"B_4way": 4, "CD4_5way": 5}
METHODS = ("frozen_l2", "ffn_lora", "qv_lora", "layernorm")
BUDGETS = (0, 5, 10, 20)
SETTINGS = ((0, -1), *product(BUDGETS[1:], range(3)))
RUN_COLUMNS = ["task", "budget", "draw", "method"]
SUMMARY_COLUMNS = ["task", "budget", "method"]
EXPECTED_RUNS = {
    (task, budget, draw, method)
    for task, (budget, draw), method in product(TASKS, SETTINGS, METHODS)
}


def _read_scores(frame, score, *, per_class=False):
    columns = [*RUN_COLUMNS, "label", score] if per_class else [*RUN_COLUMNS, score]
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Missing result columns: {sorted(missing)}")
    frame = frame[columns].copy()
    for column in ("budget", "draw"):
        numbers = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not (np.isfinite(numbers).all() and np.equal(numbers, np.floor(numbers)).all()):
            raise ValueError(f"{column} must contain finite integers.")
        frame[column] = numbers.astype(int)
    frame[score] = pd.to_numeric(frame[score], errors="raise")
    if frame[score].isna().any() or not frame[score].between(0, 1).all():
        raise ValueError(f"{score} must be finite and between 0 and 1.")
    keys = columns[:-1]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate result keys: {keys}")
    observed = set(frame[RUN_COLUMNS].itertuples(index=False, name=None))
    if observed != EXPECTED_RUNS:
        raise ValueError(
            f"Unmatched runs. Missing {sorted(EXPECTED_RUNS - observed)}. "
            f"Unexpected {sorted(observed - EXPECTED_RUNS, key=str)}."
        )
    return frame


def _summarize(frame, score, groups):
    frozen = frame.loc[frame.method.eq("frozen_l2"), [*groups[:-1], "draw", score]].rename(
        columns={score: "frozen_f1"}
    )
    paired = frame.merge(frozen, on=[*groups[:-1], "draw"], validate="many_to_one")
    paired["delta"] = paired[score] - paired["frozen_f1"]
    summary = (
        paired.groupby(groups, sort=False, observed=True)
        .agg(
            draws=("draw", "size"),
            f1_mean=(score, "mean"),
            f1_min=(score, "min"),
            f1_max=(score, "max"),
            delta_vs_frozen_mean=("delta", "mean"),
            delta_vs_frozen_min=("delta", "min"),
            delta_vs_frozen_max=("delta", "max"),
        )
        .reset_index()
    )
    summary["method"] = pd.Categorical(summary["method"], categories=METHODS, ordered=True)
    return summary.sort_values(groups).reset_index(drop=True)


def _per_class_summary(source, main):
    classes = _read_scores(source, "f1", per_class=True)
    for task, expected_size in TASKS.items():
        labels = classes.loc[classes.task.eq(task), "label"].nunique()
        if labels != expected_size:
            raise ValueError(f"{task} requires {expected_size} labels. Found {labels}.")
    grouped = classes.groupby(RUN_COLUMNS, sort=False, observed=True).f1.agg(["size", "mean"])
    aligned = main.set_index(RUN_COLUMNS).join(grouped, validate="one_to_one")
    expected_sizes = aligned.index.get_level_values("task").map(TASKS)
    if not np.array_equal(aligned["size"], expected_sizes):
        raise ValueError("Per-class results are incomplete within one or more runs.")
    if not np.allclose(aligned["macro_f1"], aligned["mean"], rtol=0, atol=1e-8):
        raise ValueError("Per-class F1 means disagree with the supplied macro-F1 scores.")
    return _summarize(classes, "f1", ["task", "budget", "label", "method"])


def donor_gain_summary(records):
    """Pair by donor and draw, then average the changes for each donor."""
    scores = {
        (r["task"], r["budget"], r["draw"], r["method"]): np.asarray(r["donor_f1"]) for r in records
    }
    changes = []
    for (task, budget, draw, method), values in scores.items():
        if values.shape != (18,) or not np.isfinite(values).all():
            raise ValueError("Expected one score per held-out Thai donor.")
        if method != "frozen_l2":
            delta = 100 * (values - scores[task, budget, draw, "frozen_l2"])
            changes.append([task, budget, method, *delta])
    gains = (
        pd.DataFrame(changes, columns=[*SUMMARY_COLUMNS, *range(18)])
        .groupby(SUMMARY_COLUMNS)
        .mean()
    )
    gains = gains.mask(gains.abs() < 1e-12, 0)
    dist = gains.quantile([0, 0.25, 0.5, 0.75, 1], axis=1).T
    dist.columns = ["min_points", "q1_points", "median_points", "q3_points", "max_points"]
    return dist.assign(
        mean_points=gains.mean(axis=1),
        improved=(gains > 0).sum(axis=1),
        tied=(gains == 0).sum(axis=1),
        declined=(gains < 0).sum(axis=1),
    ).reset_index()


def write_results(records, output):
    """Validate complete draws and export the five public summary tables."""
    rows, per_class = [], []
    for record in records:
        index = {key: record[key] for key in RUN_COLUMNS}
        metrics = {
            key: record[key]
            for key in ("macro_f1", "accuracy", "macro_precision", "balanced_accuracy")
        }
        rows.append(
            {
                **index,
                **metrics,
                "selected_epoch": record.get("selected_epoch", 0),
                "trainable_encoder_parameters": record.get("trainable_encoder_parameters", 0),
                "trainable_head_parameters": record.get("trainable_head_parameters", 0),
            }
        )
        per_class.extend({**index, **label} for label in record["classes"])
    draws, classes = pd.DataFrame(rows), pd.DataFrame(per_class)
    main = _read_scores(draws, "macro_f1")
    summary = _summarize(main, "macro_f1", SUMMARY_COLUMNS)
    summary = summary.rename(columns={f"f1_{k}": f"macro_f1_{k}" for k in ("mean", "min", "max")})
    tables = {
        "metrics_by_draw": draws,
        "metrics_summary": summary,
        "per_class_by_draw": classes,
        "per_class_summary": _per_class_summary(classes, main),
        "donor_gain_summary": donor_gain_summary(records),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return summary
