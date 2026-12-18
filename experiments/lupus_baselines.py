"""Predict SLE from donor averages of classical monocyte features.

Fit PCA or scVI once on European American training cells. Refit the classifier
at each support budget with 0, 1, 5 or 20 additional Asian donors.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit

IFN_GENES = ("IFI27", "IFI44L", "IFIT1", "ISG15", "MX1", "OAS1")
BASE_METHODS = ("scGPT+LR", "PCA+LR", "pseudobulk+LR")


def _json(path, content):
    Path(path).write_text(json.dumps(content, indent=2, default=str) + "\n")


def _save_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def _canonical_metadata(obs):
    required = {"donor_id", "disease", "population"}
    if not required.issubset(obs.columns):
        raise ValueError(f"Missing donor metadata: {sorted(required - set(obs.columns))}")
    result = obs.copy().reset_index(drop=True)
    if result[list(required)].isna().any().any():
        raise ValueError("Missing donor, disease or population annotation")
    result["donor_id"] = result.donor_id.astype(str)
    disease_map = {
        "sle": 1,
        "systemic lupus erythematosus": 1,
        "normal": 0,
        "healthy": 0,
        "healthy control": 0,
        "control": 0,
    }
    population_map = {
        "european": "European",
        "european ancestry": "European",
        "eur": "European",
        "european american": "European",
        "europeanamerican": "European",
        "asian": "Asian",
        "asian ancestry": "Asian",
        "asn": "Asian",
    }
    result["y"] = result.disease.astype(str).str.strip().str.lower().map(disease_map)
    result["population"] = result.population.astype(str).str.strip().str.lower().map(population_map)
    if result[["y", "population"]].isna().any().any():
        raise ValueError("Unexpected disease or population categories; supply SLE/normal and European/Asian")
    result["y"] = result.y.astype(int)
    if (
        "Processing_Cohort" in result
        and not pd.to_numeric(result.Processing_Cohort, errors="raise").eq(4).all()
    ):
        raise ValueError("Input includes cells outside Processing_Cohort 4")
    if "author_cell_type" in result:
        accepted = {"cM", "CD14 Mono", "CD14-positive monocyte", "classical monocyte"}
        if not result.author_cell_type.astype(str).isin(accepted).all():
            raise ValueError("Input must contain only classical/CD14 monocytes")
    if result.groupby("donor_id")[["y", "population"]].nunique().gt(1).any().any():
        raise ValueError("A donor has inconsistent disease or population metadata")
    if "soma_joinid" in result and (result.soma_joinid.isna().any() or result.soma_joinid.duplicated().any()):
        raise ValueError("Missing or duplicate Census identifiers")
    return result


def _make_splits(donors, seed):
    """Exactly EUR 32/8/8; Asian 20 query and 28 disjoint support-pool donors."""
    expected = {("European", 0): 22, ("European", 1): 26, ("Asian", 0): 22, ("Asian", 1): 26}
    actual = donors.groupby(["population", "y"]).size().to_dict()
    if actual != expected:
        raise ValueError(f"Expected cohort-4 48+48 donors, 26 SLE/22 normal each; observed {actual}")
    rng = np.random.default_rng(seed)
    assignments = {}
    for population in ["European", "Asian"]:
        for label in [0, 1]:
            group = sorted(donors.loc[donors.population.eq(population) & donors.y.eq(label), "donor_id"])
            shuffled = rng.permutation(group)
            if population == "European":
                assignments.update({d: "source_val" for d in shuffled[:4]})
                assignments.update({d: "source_test" for d in shuffled[4:8]})
                assignments.update({d: "source_train" for d in shuffled[8:]})
            else:
                assignments.update({d: "target_query" for d in shuffled[:10]})
                assignments.update({d: "target_support_pool" for d in shuffled[10:]})
    result = donors.copy()
    result["split"] = result.donor_id.map(assignments)
    expected_sizes = {
        "source_train": 32,
        "source_val": 8,
        "source_test": 8,
        "target_query": 20,
        "target_support_pool": 28,
    }
    if result.split.value_counts().to_dict() != expected_sizes or result.split.isna().any():
        raise AssertionError("Incorrect donor split construction")
    return result


def _fit_head(features, y, train, validation, weights, C_grid, max_iter):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    scaler = StandardScaler().fit(features[train])
    ztrain, zval = scaler.transform(features[train]), scaler.transform(features[validation])
    sw = np.asarray(weights)[y[train]]
    best, trials = None, []
    for C in sorted(C_grid):
        model = LogisticRegression(
            C=C, solver="lbfgs", max_iter=max_iter, tol=1e-8, fit_intercept=True, random_state=0
        )
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(ztrain, y[train], sample_weight=sw)
        p = model.predict_proba(zval)[:, 1]
        val_f1 = float(f1_score(y[validation], p >= 0.5, average="macro", labels=[0, 1], zero_division=0))
        val_auc = float(roc_auc_score(y[validation], p))
        # Recompute stationarity at the FINAL coefficients rather than optimizer history.
        residual = sw * (expit(ztrain @ model.coef_[0] + model.intercept_[0]) - y[train]) / sw.sum()
        gradient = ztrain.T @ residual + model.coef_[0] / (C * sw.sum())
        gmax = float(max(np.abs(gradient).max(), abs(residual.sum())))
        objective = float(
            (
                sw * np.logaddexp(0, -(2 * y[train] - 1) * (ztrain @ model.coef_[0] + model.intercept_[0]))
            ).sum()
            / sw.sum()
            + 0.5 * np.square(model.coef_).sum() / (C * sw.sum())
        )
        trial = {
            "C": C,
            "validation_macro_f1": val_f1,
            "validation_auroc": val_auc,
            "n_iter": int(model.n_iter_[0]),
            "final_gradient_max": gmax,
            "objective": objective,
            "convergence_warnings": [
                str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
            ],
        }
        trials.append(trial)
        if not np.isfinite(objective) or not np.isfinite(gmax):
            raise FloatingPointError("Non-finite donor logistic-regression fit")
        rank = (val_f1, val_auc, -C)  # Source-only ties: AUROC, then stronger regularisation.
        if best is None or rank > best[0]:
            best = (rank, model, trial)
    if best[2]["convergence_warnings"]:
        raise RuntimeError(f"Selected LR model did not converge: {best[2]}")
    model = best[1]
    p = model.predict_proba(scaler.transform(features))[:, 1]
    if not np.isfinite(p).all():
        raise FloatingPointError("Invalid donor probabilities")
    return p, {"selected": best[2], "trials": trials}, (model, scaler)


def _metrics(y, probability):
    from sklearn.metrics import average_precision_score, roc_auc_score

    prediction = np.asarray(probability) >= 0.5
    y = np.asarray(y)
    tp, tn = ((prediction == 1) & (y == 1)).sum(), ((prediction == 0) & (y == 0)).sum()
    fp, fn = ((prediction == 1) & (y == 0)).sum(), ((prediction == 0) & (y == 1)).sum()
    f1_positive = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_negative = 2 * tn / max(2 * tn + fp + fn, 1)
    both = len(np.unique(y)) == 2
    return {
        "macro_f1": float((f1_positive + f1_negative) / 2),
        "balanced_accuracy": float((tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2),
        "accuracy": float((tp + tn) / len(y)),
        "auroc": float(roc_auc_score(y, probability)) if both else np.nan,
        "auprc": float(average_precision_score(y, probability)) if both else np.nan,
    }


def _bootstrap(y, probabilities, n_boot, reference="PCA+LR"):
    """Paired, outcome-stratified donor bootstrap of the fixed case-control query."""
    if reference not in probabilities:
        raise ValueError(f"Missing bootstrap reference: {reference}")
    rng = np.random.default_rng(20261113)
    classes = [np.flatnonzero(y == label) for label in [0, 1]]
    scores = {name: [] for name in probabilities}
    for _ in range(n_boot):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in classes])
        for name, p in probabilities.items():
            scores[name].append(_metrics(y[index], p[index]))
    intervals, contrasts = {}, {}
    for name in probabilities:
        frame = pd.DataFrame(scores[name])
        intervals[name] = {metric: np.quantile(frame[metric], [0.025, 0.975]).tolist() for metric in frame}
        if name != reference:
            contrasts[name] = {
                metric: np.quantile(
                    frame[metric] - pd.DataFrame(scores[reference])[metric], [0.025, 0.975]
                ).tolist()
                for metric in frame
            }
    return intervals, contrasts


def _features(
    X, E, cell_donor_codes, donor_table, genes, directory, n_hvg, n_pcs, *, representation="pca", row_ids=None
):
    import anndata as ad
    import scanpy as sc
    from threadpoolctl import threadpool_limits

    donor_n = len(donor_table)
    membership = sp.csr_matrix(
        (np.ones(len(cell_donor_codes)), (cell_donor_codes, np.arange(len(cell_donor_codes)))),
        shape=(donor_n, len(cell_donor_codes)),
    )
    n_cells = np.asarray(membership.sum(1)).ravel()
    mean_pool = sp.diags(1 / n_cells) @ membership
    train_donors = donor_table.split.eq("source_train").to_numpy()
    train_cells = train_donors[cell_donor_codes]
    lognorm = X.astype(np.float64, copy=True)
    totals = np.asarray(lognorm.sum(1)).ravel()
    if (totals <= 0).any():
        raise ValueError("Zero-count monocyte")
    lognorm = lognorm.multiply((1e4 / totals)[:, None]).tocsr()
    np.log1p(lognorm.data, out=lognorm.data)
    if representation == "scvi":
        from source_scvi import fit_source_scvi

        latent, representation_metadata = fit_source_scvi(
            X, train_cells, genes, directory / "source_scvi", n_hvg=n_hvg, row_ids=row_ids
        )
        columns = np.asarray(representation_metadata["hvg_columns"], dtype=np.int64)
        representation_name = "scVI+LR"
        representation_key = "scvi"
    elif representation == "pca":
        from sklearn.decomposition import PCA

        detected = np.flatnonzero(np.asarray((X[train_cells] > 0).sum(0)).ravel() > 0)
        if len(detected) < 2:
            raise ValueError("Insufficient European training genes")
        hvg = sc.pp.highly_variable_genes(
            ad.AnnData(lognorm[train_cells][:, detected]),
            n_top_genes=min(n_hvg, len(detected)),
            flavor="seurat",
            inplace=False,
        )
        columns = detected[hvg.highly_variable.to_numpy()]
        Xtr = lognorm[train_cells][:, columns].toarray()
        with threadpool_limits(limits=1):
            pca = PCA(
                n_components=min(n_pcs, Xtr.shape[0] - 1, len(columns)),
                svd_solver="randomized",
                random_state=0,
            ).fit(Xtr)
            if not np.allclose(pca.mean_, Xtr.mean(0), atol=1e-8):
                raise AssertionError("PCA mean disagrees with source training cells")
            pcs = np.concatenate(
                [
                    pca.transform(lognorm[start : start + 2048, columns].toarray())
                    for start in range(0, len(cell_donor_codes), 2048)
                ]
            )
        latent = pcs
        representation_name = "PCA+LR"
        representation_key = "pca"
        representation_metadata = {
            "hvg_count": len(columns),
            "pc_count": int(pca.n_components_),
            "scope": "source-only gene detection/HVG/PCA, fixed across every support budget",
        }
    else:
        raise ValueError("representation must be 'pca' or 'scvi'")
    pseudobulk = (membership @ X).tocsr()
    pseudobulk = pseudobulk.multiply((1e4 / np.asarray(pseudobulk.sum(1)).ravel())[:, None]).tocsr()
    np.log1p(pseudobulk.data, out=pseudobulk.data)
    features = {
        "scGPT+LR": np.asarray(mean_pool @ E),
        representation_name: np.asarray(mean_pool @ latent),
        "pseudobulk+LR": pseudobulk[:, columns].toarray(),
    }
    marker_columns = [i for i, gene in enumerate(genes) if gene in IFN_GENES]
    marker_names = np.asarray(genes)[marker_columns].tolist()
    marker_metadata = {
        "predefined_genes": list(IFN_GENES),
        "available_genes": marker_names,
        "status": "skipped: fewer than 3 predefined genes",
    }
    if len(marker_columns) >= 3:
        donor_marker = np.asarray(mean_pool @ lognorm[:, marker_columns].toarray())
        mu = donor_marker[train_donors].mean(0)
        scale = donor_marker[train_donors].std(0)
        scale[scale < 1e-12] = 1
        features["IFN-score+LR"] = ((donor_marker - mu) / scale).mean(1, keepdims=True)
        marker_metadata.update(
            {
                "status": "included",
                "source_gene_means": mu.tolist(),
                "source_gene_scales": scale.tolist(),
                "meaning": "predefined simple interferon control; not a validated clinical score",
            }
        )
    _json(directory / "ifn_control.json", marker_metadata)
    if representation == "pca":
        np.savez_compressed(
            directory / "source_pca_basis.npz",
            columns=columns,
            feature_names=np.asarray(genes)[columns],
            mean=pca.mean_,
            components=pca.components_,
            explained_variance=pca.explained_variance_,
        )
    np.savez_compressed(
        directory / "donor_features.npz",
        donor_ids=donor_table.donor_id.to_numpy(dtype=str),
        scgpt=features["scGPT+LR"],
        **{representation_key: features[representation_name]},
        pseudobulk=features["pseudobulk+LR"],
        **({"ifn_score": features["IFN-score+LR"]} if "IFN-score+LR" in features else {}),
    )
    return features, {
        **representation_metadata,
        "source_training_donors": donor_table.loc[train_donors, "donor_id"].tolist(),
        "source_training_cells": int(train_cells.sum()),
    }


def _plot(summary, directory, *, representation="pca"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(summary)
    frame = frame[frame.evaluation.eq("Asian_query")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    colors = {
        "scGPT+LR": "#2a78d6",
        "PCA+LR": "#1baf7a",
        "scVI+LR": "#1baf7a",
        "pseudobulk+LR": "#d06c36",
        "IFN-score+LR": "#8764b3",
    }
    for ax, metric in zip(axes, ["macro_f1", "auroc", "auprc"]):
        for method, group in frame.groupby("method", sort=False):
            values = group.groupby("support_donors_requested")[metric]
            mean, lo, hi = values.mean(), values.min(), values.max()
            ax.plot(mean.index, mean.values, "o-", label=method, color=colors[method], markersize=4)
            ax.fill_between(mean.index, lo.values, hi.values, alpha=0.12, color=colors[method])
        ax.set(xlabel="Total labeled Asian support donors", ylabel=metric.replace("_", " "), ylim=(0, 1.02))
        ax.set_xticks([0, 1, 5, 20])
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("SLE vs normal: fixed 20 Asian query donors, classical monocytes")
    representation_note = "PCA basis" if representation == "pca" else "scVI model"
    fig.text(
        0.02,
        0.01,
        "Shading: support-draw range, not a confidence interval. Frozen encoder; source-only "
        + representation_note
        + ".",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(directory / "lupus_donor_adaptation.png", dpi=170)
    plt.close(fig)


def run_lupus_baselines(
    adata,
    E,
    out_dir,
    *,
    cell_cap=200,
    seeds=(0, 1, 2),
    split_seed=0,
    support_budgets=(0, 1, 5, 20),
    C_grid=(0.01, 0.1, 1.0),
    n_boot=500,
    n_hvg=2000,
    n_pcs=50,
    max_iter=5000,
    embedding_rows=None,
    representation="pca",
):
    """Run cohort-4 donor baselines; accepts AnnData/array or h5ad/npy paths.

    The optional embedding_rows CSV/DataFrame must match input soma_joinid order
    exactly. Metadata acquisition and independent alignment verification belong
    upstream. ``representation="scvi"`` replaces PCA with source-training-only
    scVI latent means and retains donor pooling and every classification setting.
    The default ``"pca"`` preserves the earlier experiment. Use a separate output
    directory for each representation. Returns summary, predictions, comparisons
    and donor split tables.
    """
    import anndata as ad

    if representation not in {"pca", "scvi"}:
        raise ValueError("representation must be 'pca' or 'scvi'")
    reference = "PCA+LR" if representation == "pca" else "scVI+LR"
    if isinstance(adata, (str, Path)):
        adata = ad.read_h5ad(adata)
    if isinstance(E, (str, Path)):
        E = np.load(E)
    E = np.asarray(E, dtype=np.float64)
    obs = _canonical_metadata(adata.obs)
    if E.ndim != 2 or len(E) != len(obs) or not np.isfinite(E).all():
        raise ValueError("Cell embeddings are not finite or have incorrect row count")
    if embedding_rows is not None:
        manifest = pd.read_csv(embedding_rows) if isinstance(embedding_rows, (str, Path)) else embedding_rows
        if "soma_joinid" not in obs or not np.array_equal(
            manifest.soma_joinid.to_numpy(), obs.soma_joinid.to_numpy()
        ):
            raise ValueError("Cell embedding row manifest does not match raw-count AnnData")
    if cell_cap < 1 or n_boot < 2 or not seeds or not C_grid or min(C_grid) <= 0:
        raise ValueError("Invalid cell cap, bootstrap, support seed or regularisation grid")
    genes = (
        adata.var.feature_name.astype(str).to_numpy()
        if "feature_name" in adata.var
        else adata.var_names.astype(str).to_numpy()
    )
    if len(np.unique(genes)) != len(genes):
        raise ValueError("Gene symbols must be unique")
    X = sp.csr_matrix(adata.X, dtype=np.float64)
    for start in range(0, X.nnz, 5_000_000):
        values = X.data[start : start + 5_000_000]
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values, np.rint(values), atol=1e-6)
        ):
            raise ValueError("Input must contain finite nonnegative raw counts")
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # Uniform within-donor sampling is independent of diagnosis and ancestry.
    rng = np.random.default_rng(0)
    chosen = []
    for index in obs.groupby("donor_id", sort=True).indices.values():
        chosen.extend(rng.choice(index, min(cell_cap, len(index)), replace=False).tolist())
    chosen = np.sort(chosen)
    obs = obs.iloc[chosen].copy().reset_index(drop=True)
    obs["input_row"] = chosen
    X, E = X[chosen], E[chosen]
    donors = (
        obs.groupby("donor_id", sort=True)
        .agg(population=("population", "first"), y=("y", "first"), n_cells=("donor_id", "size"))
        .reset_index()
    )
    donors = _make_splits(donors, split_seed)
    budgets = sorted({int(k) for k in support_budgets})
    if not budgets or min(budgets) < 0 or max(budgets) > 28:
        raise ValueError("Support budgets must lie between 0 and 28 TOTAL donors")
    codes = pd.Categorical(obs.donor_id, categories=donors.donor_id).codes
    if (codes < 0).any() or not np.array_equal(donors.donor_id.to_numpy()[codes], obs.donor_id.to_numpy()):
        raise AssertionError("Incorrect donor feature pooling alignment")
    obs["split"] = donors.split.to_numpy()[codes]
    obs.to_csv(directory / "selected_cell_rows.csv", index=False)
    donors.to_csv(directory / "donor_splits.csv", index=False)
    support_pool = sorted(donors.loc[donors.split.eq("target_support_pool"), "donor_id"])
    draws = {int(seed): np.random.default_rng(seed).permutation(support_pool).tolist() for seed in seeds}
    _json(directory / "support_donor_draws.json", draws)
    print(f"Lupus: {len(donors)} donors, {len(obs):,} classical monocytes, max {cell_cap}/donor", flush=True)
    features, representation_metadata = _features(
        X,
        E,
        codes,
        donors,
        genes,
        directory,
        n_hvg,
        n_pcs,
        representation=representation,
        row_ids=obs.soma_joinid.to_numpy() if "soma_joinid" in obs else chosen,
    )
    config = {
        "task": "donor SLE vs normal",
        "positive_label": "SLE",
        "cohort": "Processing_Cohort 4",
        "cell_type": "classical/CD14 monocytes",
        "cell_cap": cell_cap,
        "split_seed": split_seed,
        "support_budgets_total_donors": budgets,
        "support_seeds": list(seeds),
        "source_validation": "8 European donors only; choose macro-F1, then AUROC, then lower C",
        "source_training_diagnoses": {"SLE": 18, "normal": 14},
        "Asian_query_diagnoses": {"SLE": 10, "normal": 10},
        "Asian_support_pool_diagnoses": {"SLE": 16, "normal": 12},
        "target_validation_donors": 0,
        "C_grid": list(C_grid),
        "max_iter": max_iter,
        "preprocessing": representation_metadata,
        "classification_threshold": 0.5,
        "donor_features": (
            "mean cell scGPT; mean cell PCs; log-normalised raw donor pseudobulk"
            if representation == "pca"
            else "mean cell scGPT; mean cell scVI latent means; log-normalised raw donor pseudobulk"
        ),
        "class_weights": "fixed European source-training diagnosis frequencies, identical across methods",
        "head_scaler": "fit European training plus the permitted Asian support donors",
        "encoder": "frozen cached scGPT; classifier-only adaptation; no encoder fine-tuning",
        "bootstrap": f"{n_boot} paired outcome-stratified donor draws, fixed seed20261113",
        "uncertainty": "same 20 query donors across seeds, not 60 independent patients; case-control AUPRC prevalence is 0.5",
        "input_row_sha256": hashlib.sha256(
            obs[["donor_id", "input_row"]].to_csv(index=False).encode()
        ).hexdigest(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scanpy", "scikit-learn"]
        },
    }
    _json(directory / "config.json", config)
    y = donors.y.to_numpy()
    train = donors.split.eq("source_train").to_numpy()
    val = donors.split.eq("source_val").to_numpy()
    query = donors.split.eq("target_query").to_numpy()
    source_test = donors.split.eq("source_test").to_numpy()
    class_counts = np.bincount(y[train], minlength=2)
    weights = class_counts.sum() / (2 * class_counts)
    repetitions = ([(0, -1)] if 0 in budgets else []) + [
        (k, int(seed)) for seed in seeds for k in budgets if k
    ]
    summary, predictions, comparisons = [], [], []
    for k, seed in repetitions:
        selected = [] if not k else draws[seed][:k]
        support = donors.donor_id.isin(selected).to_numpy()
        fit = train | support
        if (fit & (val | query | source_test)).any() or (
            support & ~donors.split.eq("target_support_pool").to_numpy()
        ).any():
            raise AssertionError("Support or training donors overlap validation/test")
        composition = np.bincount(y[support], minlength=2)
        run_predictions, fits = {}, {}
        run_dir = directory / f"k{k}_seed{seed}"
        run_dir.mkdir(exist_ok=True)
        for method, matrix in features.items():
            p, details, (model, scaler) = _fit_head(matrix, y, fit, val, weights, C_grid, max_iter)
            run_predictions[method], fits[method] = p, details
            np.savez_compressed(
                run_dir / f"{method.replace('+', '_')}_head.npz",
                coef=model.coef_,
                intercept=model.intercept_,
                scaler_mean=scaler.mean_,
                scaler_scale=scaler.scale_,
            )
            for index, donor in donors.iterrows():
                predictions.append(
                    {
                        "method": method,
                        "support_donors_requested": k,
                        "support_seed": seed,
                        "donor_id": donor.donor_id,
                        "population": donor.population,
                        "split": donor.split,
                        "n_cells": donor.n_cells,
                        "y_true": int(y[index]),
                        "p_SLE": float(p[index]),
                        "y_pred": int(p[index] >= 0.5),
                        "used_in_fit": bool(fit[index]),
                    }
                )
        intervals, contrasts = _bootstrap(
            y[query], {name: p[query] for name, p in run_predictions.items()}, n_boot, reference=reference
        )
        for method, p in run_predictions.items():
            for evaluation, mask in [("Asian_query", query), ("European_test", source_test)]:
                point = _metrics(y[mask], p[mask])
                record = {
                    "method": method,
                    "evaluation": evaluation,
                    "support_donors_requested": k,
                    "support_seed": seed,
                    "support_SLE": int(composition[1]),
                    "support_normal": int(composition[0]),
                    "query_donors": int(mask.sum()),
                    "selected_C": fits[method]["selected"]["C"],
                    **point,
                }
                if evaluation == "Asian_query":
                    for metric, interval in intervals[method].items():
                        record.update({f"{metric}_lo": interval[0], f"{metric}_hi": interval[1]})
                summary.append(record)
            if method != reference:
                a, b = _metrics(y[query], p[query]), _metrics(y[query], run_predictions[reference][query])
                comparison = {
                    "method": method,
                    "reference": reference,
                    "support_donors_requested": k,
                    "support_seed": seed,
                }
                for metric in a:
                    comparison.update(
                        {
                            f"delta_{metric}": a[metric] - b[metric],
                            f"delta_{metric}_lo": contrasts[method][metric][0],
                            f"delta_{metric}_hi": contrasts[method][metric][1],
                        }
                    )
                comparisons.append(comparison)
        _json(run_dir / "fit_diagnostics.json", {"support_donors": selected, "methods": fits})
        _save_csv(directory / "summary.csv", summary)
        _save_csv(directory / "donor_predictions.csv", predictions)
        _save_csv(directory / "paired_comparisons.csv", comparisons)
        print(
            f"k={k} seed={seed} support SLE/normal={composition[1]}/{composition[0]}: "
            + "; ".join(
                f"{method} Asian F1={_metrics(y[query], p[query])['macro_f1']:.3f}"
                for method, p in run_predictions.items()
            ),
            flush=True,
        )
    _plot(summary, directory, representation=representation)
    _json(
        directory / "completion.json",
        {
            "completed": True,
            "independent_donors": 96,
            "Asian_query_donors": 20,
            "methods": list(features),
            "evaluated_support_draws": len(repetitions),
            "summary_rows": len(summary),
        },
    )
    return {
        "summary": pd.DataFrame(summary),
        "predictions": pd.DataFrame(predictions),
        "comparisons": pd.DataFrame(comparisons),
        "donors": donors,
    }
