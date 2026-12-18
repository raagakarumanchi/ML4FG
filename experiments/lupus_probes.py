"""CPU-only head comparisons using verified, frozen scGPT Lupus features."""

import hashlib
import importlib.metadata
import json
import warnings

import numpy as np
import pandas as pd
from lupus_baselines import _fit_head, _metrics
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SETTINGS = ((0, -1), (20, 0), (20, 1), (20, 2))
REFERENCE = "Historical frozen LR"
LDA = "Shrinkage LDA"
WEIGHTED = "Support-weighted LR"
REPORT_METRICS = ("macro_f1", "auroc", "auprc", "balanced_accuracy")
REPRODUCTION_TOLERANCE = 1e-6


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype={"donor_id": str}, keep_default_na=False)


def load_donor_features(path, donors):
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["donor_ids"].astype(str), donors.donor_id.to_numpy()):
            raise ValueError("The feature cache and the donor table have different donor orders.")
        features = np.ascontiguousarray(archive["scgpt"], dtype=np.float64)
    if features.shape != (len(donors), 512) or not np.isfinite(features).all():
        raise ValueError("Expected finite, 512-dimensional donor embeddings.")
    return features


def fitted_variants(features, y, fit, val, support, weights, config, score):
    scaler = StandardScaler().fit(features[fit])
    z = scaler.transform(features)
    candidates = {LDA: [], WEIGHTED: []}
    for shrinkage in (0.5, 0.9, "auto"):
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage, priors=[0.5, 0.5])
        model.fit(z[fit], y[fit])
        val_prob = model.predict_proba(z[val])[:, 1]
        measure = score(y[val], val_prob)
        candidates[LDA].append(
            (
                model,
                {
                    "shrinkage": shrinkage,
                    "validation_macro_f1": measure["macro_f1"],
                    "validation_auroc": measure["auroc"],
                },
            )
        )
    for multiplier in (1, 2, 4) if support.any() else (1,):
        sample_weights = weights[y[fit]] * np.where(support[fit], multiplier, 1)
        for C in config["C_grid"]:
            model = LogisticRegression(
                C=C, solver="lbfgs", max_iter=config["max_iter"], tol=1e-8, random_state=0
            )
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(z[fit], y[fit], sample_weight=sample_weights)
            converged = not any(issubclass(warning.category, ConvergenceWarning) for warning in recorded)
            val_prob = model.predict_proba(z[val])[:, 1]
            measure = score(y[val], val_prob)
            candidates[WEIGHTED].append(
                (
                    model,
                    {
                        "support_multiplier": multiplier,
                        "C": C,
                        "validation_macro_f1": measure["macro_f1"],
                        "validation_auroc": measure["auroc"],
                        "converged": converged,
                        "iterations": int(model.n_iter_[0]),
                    },
                )
            )
    fitted = {}
    for name, trials in candidates.items():
        index = max(
            range(len(trials)),
            key=lambda i: (
                trials[i][1]["validation_macro_f1"],
                trials[i][1]["validation_auroc"],
                -i,
            ),
        )
        model, selected = trials[index]
        if selected.get("converged") is False:
            raise RuntimeError(f"Selected support-weighted LR did not converge: {selected}")
        probability = model.predict_proba(z)[:, 1]
        if not np.isfinite(probability).all():
            raise FloatingPointError(f"Non-finite case probabilities for {name}.")
        fitted[name] = probability, {"selected": selected, "trials": [item[1] for item in trials]}
    return fitted


def paired_intervals(query_labels, all_predictions, score, n_boot):
    # Repeat the same stratified donor sample across methods and all support draws.
    rng = np.random.default_rng(20261113)
    groups = [np.flatnonzero(query_labels == outcome) for outcome in (0, 1)]
    sample = np.column_stack([rng.choice(group, size=(n_boot, len(group))) for group in groups])
    samples = np.vstack([np.arange(len(query_labels)), sample])
    rows = []
    for budget, draws in ((0, [-1]), (20, [0, 1, 2])):
        values = {}
        for draw in draws:
            for method in (REFERENCE, LDA, WEIGHTED):
                p = all_predictions[(budget, draw, method)]
                values[(draw, method)] = np.array(
                    [
                        [row[metric] for metric in REPORT_METRICS]
                        for row in (score(query_labels[index], p[index]) for index in samples)
                    ]
                )
        for method in (LDA, WEIGHTED):
            delta = np.mean([values[(draw, method)] - values[(draw, REFERENCE)] for draw in draws], axis=0)
            low, high = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            for i, metric in enumerate(REPORT_METRICS):
                rows.append(
                    {
                        "method": method,
                        "reference": REFERENCE,
                        "budget": budget,
                        "support_draws": len(draws),
                        "evaluated_donors": len(query_labels),
                        "metric": metric,
                        "delta": delta[0, i],
                        "ci_low": low[i],
                        "ci_high": high[i],
                    }
                )
    return pd.DataFrame(rows)


def plot_comparison(draw_metrics, output):
    import matplotlib.pyplot as plt

    methods = [(REFERENCE, "#425269"), (LDA, "#277862"), (WEIGHTED, "#B65329")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), layout="constrained")
    query = draw_metrics.loc[draw_metrics.split.eq("target_query")]
    for ax, metric, label in zip(axes, ("macro_f1", "auroc"), ("Macro-F1", "AUROC"), strict=True):
        for offset, (method, color) in zip((-0.13, 0, 0.13), methods, strict=True):
            scores = query.loc[query.method.eq(method)].groupby("budget")[metric].agg(["mean", "min", "max"])
            mean = scores["mean"]
            ax.errorbar(
                np.arange(2) + offset,
                mean,
                yerr=np.maximum(0, [mean - scores["min"], scores["max"] - mean]),
                color=color,
                marker="o",
                capsize=4,
                linewidth=1.8,
                label=method,
            )
        ax.set_xticks([0, 1], ["0", "20"])
        ax.set(xlabel="Labeled Asian support donors", title=label, ylim=(0, 1.03))
        ax.grid(axis="y", color="#D8DFE8", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        frameon=False,
        title="Points show draw means; whiskers span the observed draws",
    )
    fig.suptitle("Lupus diagnosis with identical frozen scGPT embeddings", fontweight="bold")
    fig.savefig(output / "cached_scgpt_head_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)


def run(embedding_path, output, baseline, n_boot):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty output folder: {output}")
    if n_boot < 2:
        raise ValueError("Use at least two bootstrap replicates.")
    old = baseline / "results"
    config = json.loads((old / "config.json").read_text())
    donors = read_csv(old / "donor_splits.csv")
    expected = {
        ("source_train", 0): 14,
        ("source_train", 1): 18,
        ("source_val", 0): 4,
        ("source_val", 1): 4,
        ("source_test", 0): 4,
        ("source_test", 1): 4,
        ("target_query", 0): 10,
        ("target_query", 1): 10,
        ("target_support_pool", 0): 12,
        ("target_support_pool", 1): 16,
    }
    if (
        not donors.donor_id.is_unique
        or donors.groupby(["split", "y"]).size().to_dict() != expected
        or config["classification_threshold"] != 0.5
    ):
        raise ValueError("The baseline donor partitions, diagnoses, or cutoff have changed.")
    features = load_donor_features(embedding_path, donors)
    fit_head, score = _fit_head, _metrics
    reference = read_csv(old / "donor_predictions.csv").query('method == "scGPT+LR"')
    summary = read_csv(old / "summary.csv").query('method == "scGPT+LR"')
    draws = json.loads((old / "support_donor_draws.json").read_text())
    pool = sorted(donors.loc[donors.split.eq("target_support_pool"), "donor_id"])
    for draw in (0, 1, 2):
        if draws[str(draw)] != np.random.default_rng(draw).permutation(pool).tolist():
            raise ValueError(f"The saved donor support draw {draw} has changed.")
    y = donors.y.to_numpy(dtype=np.int64)
    source = donors.split.eq("source_train").to_numpy()
    val = donors.split.eq("source_val").to_numpy()
    query = donors.split.eq("target_query").to_numpy()
    test = donors.split.eq("source_test").to_numpy()
    class_counts = np.bincount(y[source])
    weights = class_counts.sum() / (2 * class_counts)
    metrics, predictions, diagnostics, query_predictions = [], [], {}, {}
    cached_baselines = {}
    with threadpool_limits(limits=1):
        # Verify the baseline in every planned setting before evaluating novel heads.
        for budget, draw in SETTINGS:
            support_ids = draws[str(draw)][:budget] if budget else []
            support = donors.donor_id.isin(support_ids).to_numpy()
            fit = source | support
            if (fit & (val | query | test)).any() or support.sum() != budget:
                raise ValueError("Invalid support assignment or donor leakage.")
            p, details, _ = fit_head(features, y, fit, val, weights, config["C_grid"], config["max_iter"])
            ref = reference.loc[
                reference.support_donors_requested.eq(budget) & reference.support_seed.eq(draw)
            ]
            if not ref.donor_id.is_unique or set(ref.donor_id) != set(donors.donor_id):
                raise ValueError("Missing or duplicated historical donor predictions.")
            ref = ref.set_index("donor_id").loc[donors.donor_id]
            ref_C = summary.loc[
                summary.support_donors_requested.eq(budget) & summary.support_seed.eq(draw), "selected_C"
            ]
            difference = float(np.max(np.abs(p - ref.p_SLE.to_numpy())))
            if (
                difference > REPRODUCTION_TOLERANCE
                or set(ref_C) != {details["selected"]["C"]}
                or not np.array_equal(ref.y_true.to_numpy(), y)
                or not np.array_equal(ref.used_in_fit.to_numpy(), fit)
                or not np.array_equal(ref.y_pred.to_numpy(), p >= 0.5)
            ):
                raise ValueError(
                    f"Historical fit did not reproduce for {(budget, draw)}. Max deviation: {difference:.3g}"
                )
            key = f"k{budget}_draw{draw}"
            diagnostics[key] = {
                "historical_max_probability_difference": difference,
                "support_ids": support_ids,
                "historical_refit": details,
            }
            cached_baselines[(budget, draw)] = (p, fit, support)
        for (budget, draw), (p, fit, support) in cached_baselines.items():
            fitted = fitted_variants(features, y, fit, val, support, weights, config, score)
            diagnostics[f"k{budget}_draw{draw}"].update({method: data[1] for method, data in fitted.items()})
            for method, probability in {
                REFERENCE: p,
                **{name: data[0] for name, data in fitted.items()},
            }.items():
                query_predictions[(budget, draw, method)] = probability[query]
                for split, mask in (("source_test", test), ("target_query", query)):
                    metrics.append(
                        {
                            "method": method,
                            "budget": budget,
                            "draw": draw,
                            "split": split,
                            "donors": int(mask.sum()),
                            **score(y[mask], probability[mask]),
                        }
                    )
                    for index in np.flatnonzero(mask):
                        predictions.append(
                            {
                                "method": method,
                                "budget": budget,
                                "draw": draw,
                                "split": split,
                                "donor_id": donors.donor_id.iloc[index],
                                "y": int(y[index]),
                                "probability": float(probability[index]),
                                "threshold": 0.5,
                            }
                        )
        intervals = paired_intervals(y[query], query_predictions, score, n_boot)

    output.mkdir(parents=True, exist_ok=True)
    by_draw = pd.DataFrame(metrics)
    grouped = by_draw.groupby(["split", "budget", "method"], sort=False)
    means = grouped[list(REPORT_METRICS)].mean().join(grouped["draw"].size().rename("draws")).reset_index()
    by_draw.to_csv(output / "metrics_by_draw.csv", index=False)
    means.to_csv(output / "metrics_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "donor_predictions.csv", index=False)
    intervals.to_csv(output / "paired_donor_deltas.csv", index=False)
    (output / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    plot_comparison(by_draw, output)
    provenance = {
        "features_sha256": sha256(embedding_path),
        "historical_probability_tolerance": REPRODUCTION_TOLERANCE,
        "historical_predictions_compared": len(SETTINGS) * len(donors),
        "input_files": {
            name: sha256(old / name)
            for name in (
                "config.json",
                "donor_splits.csv",
                "support_donor_draws.json",
                "donor_predictions.csv",
            )
        },
        "budget_draws": SETTINGS,
        "threshold": 0.5,
        "bootstrap_reps": n_boot,
        "uncertainty": "Outcome-stratified paired bootstrap of the same 20 query donors; conditional on fitted models and saved support draws.",
        "selection": "Eight source validation diagnoses only. Macro-F1, then AUROC, then preset candidate order.",
        "encoder": "Frozen previously computed scGPT embeddings.",
        "versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")
        },
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return means
