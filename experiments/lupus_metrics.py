"""Score donor-level predictions and bootstrap paired differences within diagnosis."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPORT_METRICS = {
    "macro_f1": "Macro-F1",
    "auroc": "AUROC",
    "auprc": "Average precision",
    "balanced_accuracy": "Balanced accuracy",
}


def _prediction_scores(y, probability, threshold):
    prediction = probability >= threshold
    tn = np.count_nonzero((y == 0) & ~prediction)
    fp = np.count_nonzero((y == 0) & prediction)
    fn = np.count_nonzero((y == 1) & ~prediction)
    tp = np.count_nonzero((y == 1) & prediction)
    return {
        "macro_f1": (tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)),
        "auroc": roc_auc_score(y, probability),
        "auprc": average_precision_score(y, probability),
        "balanced_accuracy": (tn / (tn + fp) + tp / (tp + fn)) / 2,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _validate_report_predictions(predictions):
    required = {"method", "budget", "draw", "donor_id", "split", "y", "probability", "threshold"}
    missing = required.difference(predictions.columns)
    if missing or predictions.empty:
        raise ValueError(
            f"Prediction rows and required columns are needed. Missing columns: {sorted(missing)}"
        )
    if predictions[list(required)].isna().any().any():
        raise ValueError("Prediction keys, diagnosis, scores, and thresholds must be present.")
    checked = predictions.copy()
    checked["donor_id"] = checked["donor_id"].astype(str)
    if not checked["split"].isin(["source_test", "target_query"]).all():
        raise ValueError("Unexpected split in prediction rows.")
    if not checked["y"].isin([0, 1]).all():
        raise ValueError("Expected binary diagnosis coded as 0 for healthy and 1 for SLE.")
    if not checked[["probability", "threshold"]].apply(lambda col: col.between(0, 1)).all().all():
        raise ValueError("Probabilities and thresholds must be contained in [0, 1].")
    if checked.duplicated(["method", "budget", "draw", "split", "donor_id"]).any():
        raise ValueError("More than one prediction for the same donor and fit.")
    if "target_query" not in set(checked["split"]):
        raise ValueError("At least one target-query fit is required.")
    split_ids = {}
    for split, split_rows in checked.groupby("split", sort=False):
        reference = None
        for _, rows in split_rows.groupby(["method", "budget", "draw"], sort=False):
            labels = rows.set_index("donor_id")["y"].sort_index()
            if reference is None:
                reference = labels
                if set(labels) != {0, 1}:
                    raise ValueError(f"Both diagnoses are required for {split} scoring.")
            if not labels.equals(reference):
                raise ValueError(f"Donor IDs and diagnoses differ across {split} fits.")
            if rows["threshold"].nunique() != 1:
                raise ValueError(f"Threshold varies within a {split} fit.")
        split_ids[split] = set(reference.index)
    if split_ids.get("source_test", set()) & split_ids["target_query"]:
        raise ValueError("Source-test and target-query donors overlap.")
    return checked


def _report_tables(predictions):
    per_run = []
    keys = ["method", "budget", "draw", "split"]
    for fit, rows in predictions.groupby(keys, sort=False):
        record = dict(zip(keys, fit))
        record.update(
            _prediction_scores(rows.y.to_numpy(), rows.probability.to_numpy(), rows.threshold.to_numpy())
        )
        record["donors"] = len(rows)
        record["threshold"] = rows.threshold.iloc[0]
        for name in ("fit_seconds", "trainable_params"):
            if name in rows:
                values = rows[name].dropna().unique()
                if len(values) > 1:
                    raise ValueError(f"{name} varies within fit {fit}.")
                record[name] = values[0] if len(values) else np.nan
        per_run.append(record)
    per_run = pd.DataFrame(per_run).sort_values(["split", "method", "budget", "draw"])
    groups = per_run.groupby(["split", "method", "budget"], sort=False)
    measures = [*REPORT_METRICS, "tn", "fp", "fn", "tp", "threshold"]
    summary = groups[measures].mean().join(groups["draw"].size().rename("draws"))
    summary = summary.join(groups["donors"].first())
    for metric in REPORT_METRICS:
        summary = summary.join(groups[metric].agg(["min", "max"]).add_prefix(f"{metric}_"))
    for name in ("fit_seconds", "trainable_params"):
        if name in per_run:
            summary = summary.join(groups[name].mean())
    return per_run, summary.reset_index()


def _paired_donor_deltas(predictions, anchor, n_boot):
    rows = predictions[predictions.split.eq("target_query")]
    fits = {
        fit: group.set_index("donor_id").sort_index()
        for fit, group in rows.groupby(["method", "budget", "draw"], sort=False)
    }
    labels = next(iter(fits.values())).y.to_numpy()
    classes = [np.flatnonzero(labels == outcome) for outcome in (0, 1)]
    rng = np.random.default_rng(20261130)
    samples = np.column_stack([rng.choice(ix, size=(n_boot, len(ix))) for ix in classes])
    samples = np.vstack([np.arange(len(labels)), samples])
    metrics = list(REPORT_METRICS)
    compared_fits = {}
    for method, budget, draw in sorted(fits):
        if method != anchor and (anchor, budget, draw) in fits:
            compared_fits.setdefault((method, budget), []).append(draw)
    used_fits = {
        (method, budget, draw)
        for (comparison, budget), draws in compared_fits.items()
        for draw in draws
        for method in (comparison, anchor)
    }

    def boot_scores(group):
        y = group.y.to_numpy()
        probability = group.probability.to_numpy()
        threshold = group.threshold.to_numpy()
        return np.array(
            [
                list(_prediction_scores(y[ix], probability[ix], threshold[ix]).values())[: len(metrics)]
                for ix in samples
            ]
        )

    sampled_scores = {fit: boot_scores(fits[fit]) for fit in used_fits}
    deltas, draw_deltas = [], []
    for (method, budget), draws in compared_fits.items():
        differences = [
            sampled_scores[(method, budget, draw)] - sampled_scores[(anchor, budget, draw)] for draw in draws
        ]
        for draw, scores in [(None, np.mean(differences, axis=0)), *zip(draws, differences)]:
            low, high = np.quantile(scores[1:], [0.025, 0.975], axis=0)
            for metric, point, lo, hi in zip(metrics, scores[0], low, high):
                row = {
                    "method": method,
                    "anchor": anchor,
                    "budget": budget,
                    "query_donors": len(labels),
                    "metric": metric,
                    "delta": point,
                    "ci_low": lo,
                    "ci_high": hi,
                }
                if draw is None:
                    deltas.append(dict(row, paired_draws=len(draws)))
                else:
                    draw_deltas.append(dict(row, draw=draw))
    columns = ["query_donors", "metric", "delta", "ci_low", "ci_high"]
    keys = ["method", "anchor", "budget"]
    return (
        pd.DataFrame(deltas, columns=keys + ["paired_draws"] + columns),
        pd.DataFrame(draw_deltas, columns=keys + ["draw"] + columns),
    )
