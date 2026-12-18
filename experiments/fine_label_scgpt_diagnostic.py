"""Evaluate subtype classification on held-out Thai donors.

Supply aligned counts, metadata and scGPT embeddings. Feature selection and
PCA or scVI use only source training cells. Thai support labels are available
to the classifier at the requested support budget.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

TASKS = {
    "CD4_5way": ("author_cell_type", ["CD4+_T_naive", "CD4+_T_cm", "CD4+_T_em", "CD4+_T_cyt", "Treg"]),
    "CD8_3way": ("author_cell_type", ["CD8+_T_naive", "CD8+_T_GZMKhi", "CD8+_T_GZMBhi"]),
    "B_4way": ("author_cell_type", ["naive_B", "memory_B_IGHMhi", "memory_B_IGHMlo", "atypical_B"]),
    "gdT_2way": ("author_cell_type", ["gdT_GZMKhi", "gdT_GZMBhi"]),
    "NK_2way": ("Annotation_Level4", ["CD16+_NK_FCER1Ghi_KLRC2lo", "CD16+_NK_FCER1Glo_KLRC2hi"]),
}
SOURCE_POPULATIONS = ["Singaporean Chinese", "Singaporean Malay", "Singaporean Indian", "Japanese", "Korean"]
METHODS = ("scGPT+LR", "PCA+LR")


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def _csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    empty_columns = {
        "summary.csv": ["task", "method", "support_donors_requested", "support_seed", "macro_f1"],
        "per_class.csv": ["task", "method", "support_donors_requested", "support_seed", "label", "f1"],
        "comparisons.csv": [
            "task",
            "support_donors_requested",
            "support_seed",
            "delta_macro_f1_scgpt_minus_pca",
        ],
        "skipped_tasks.csv": ["task", "reason", "classes"],
        "class_support.csv": ["task", "label", "population", "split", "cells", "donors"],
    }
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=empty_columns[path.name])
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _scores(y, prediction, k):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=np.arange(k), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "balanced_accuracy": float(recall.mean()),
    }, (precision, recall, f1, support)


def _fit_probe(
    Xtr,
    ytr,
    Xval,
    yval,
    class_weights,
    *,
    device,
    l2_grid=(1e-4, 1e-3, 1e-2),
    max_iter=500,
    seed=0,
    return_model=False,
):
    """Notebook's full-batch L-BFGS LR, with fixed source class weights.

    Train-only standardisation is recomputed after adding permitted support cells.
    Hyperparameters use exclusively non-Thai source validation donors.
    """
    import torch
    from torch import nn

    k = len(class_weights)
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6

    def transform(x):
        return torch.as_tensor((x - mu) / sd, dtype=torch.float32, device=device)

    Xt, yt, Xv = transform(Xtr), torch.as_tensor(ytr, dtype=torch.long, device=device), transform(Xval)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device))
    best = (-np.inf, None, None)
    trials = []
    for l2 in l2_grid:
        torch.manual_seed(seed)
        head = nn.Linear(Xtr.shape[1], k).to(device)
        opt = torch.optim.LBFGS(
            head.parameters(),
            lr=1,
            max_iter=max_iter,
            history_size=20,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
        )

        def closure(opt=opt, head=head, l2=l2):
            opt.zero_grad()
            loss = loss_fn(head(Xt), yt) + l2 * head.weight.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val_pred = head(Xv).argmax(1).cpu().numpy()
            val_score = _scores(yval, val_pred, k)[0]["macro_f1"]
            objective = float((loss_fn(head(Xt), yt) + l2 * head.weight.square().sum()).cpu())
        if not np.isfinite(objective):
            raise FloatingPointError("Non-finite logistic-regression objective")
        state = opt.state[next(iter(head.parameters()))]
        trials.append(
            {
                "l2": l2,
                "validation_macro_f1": val_score,
                "objective": objective,
                "iterations": int(state.get("n_iter", 0)),
                "hit_iteration_limit": int(state.get("n_iter", 0)) >= max_iter,
            }
        )
        if trials[-1]["hit_iteration_limit"]:
            print(
                f"  LR warning: reached max_iter={max_iter} at l2={l2}; inspect fit diagnostics", flush=True
            )
        if val_score > best[0]:
            best = (val_score, l2, {key: value.detach().clone() for key, value in head.state_dict().items()})
    head.load_state_dict(best[2])
    head.eval()

    def predict(X):
        with torch.no_grad():
            result = np.concatenate(
                [
                    torch.softmax(head(transform(X[start : start + 8192])), dim=1).cpu().numpy()
                    for start in range(0, len(X), 8192)
                ]
            )
        if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1, atol=1e-5):
            raise FloatingPointError("Invalid predicted probabilities")
        return result

    diagnostics = {"chosen_l2": best[1], "validation_macro_f1": best[0], "trials": trials}
    if return_model:
        return predict, diagnostics, (head, mu, sd)
    return predict, diagnostics


def _source_pca(X, source_train, genes, directory, *, n_hvg=2000, n_pcs=50):
    """Per-cell transforms need no fit; every learned operation uses source_train."""
    import anndata as ad
    import scanpy as sc
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    # X is a task-specific raw CSR matrix; the library size uses all retained genes.
    normalised = X.astype(np.float32, copy=True)
    totals = np.asarray(normalised.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Zero-count cell in diagnostic task")
    normalised = normalised.multiply((1e4 / totals)[:, None]).tocsr()
    np.log1p(normalised.data, out=normalised.data)
    detected = np.asarray((normalised[source_train] > 0).sum(axis=0)).ravel() > 0
    detected_columns = np.flatnonzero(detected)
    if len(detected_columns) < 2 or source_train.sum() < 3:
        raise ValueError("Insufficient source training cells or detected genes for PCA")
    train = ad.AnnData(normalised[source_train][:, detected_columns])
    hv = sc.pp.highly_variable_genes(
        train, n_top_genes=min(n_hvg, len(detected_columns)), flavor="seurat", inplace=False
    )
    columns = detected_columns[hv.highly_variable.to_numpy()]
    if len(columns) < 2:
        raise ValueError("Fewer than two source-trained HVGs")
    Xtrain = normalised[source_train][:, columns].toarray()
    # Bound BLAS parallelism after encoder inference; nested CPU thread pools
    # can otherwise stall randomized SVD on the Colab runtime.
    with threadpool_limits(limits=1, user_api="blas"):
        pca = PCA(
            n_components=min(n_pcs, len(Xtrain) - 1, len(columns)), svd_solver="randomized", random_state=0
        ).fit(Xtrain)
        if not np.allclose(pca.mean_, Xtrain.mean(0), atol=1e-5):
            raise AssertionError("PCA mean does not equal source-training mean")
        Z = np.empty((X.shape[0], pca.n_components_), dtype=np.float32)
        for start in range(0, len(Z), 8192):
            Z[start : start + 8192] = pca.transform(normalised[start : start + 8192, columns].toarray())
    np.savez_compressed(
        directory / "pca_source_basis.npz",
        columns=columns,
        genes=np.asarray(genes)[columns].astype(str),
        mean=pca.mean_,
        components=pca.components_,
        explained_variance=pca.explained_variance_,
    )
    return Z, {
        "source_train_cells": int(source_train.sum()),
        "hvg_count": len(columns),
        "pc_count": int(pca.n_components_),
        "basis_scope": "source training donors only; fixed across support budgets",
    }


def _paired_bootstrap(y, predictions, donors, k, *, n_boot=200, methods=METHODS):
    groups = pd.Series(np.arange(len(y))).groupby(np.asarray(donors)).indices
    keys = list(groups)
    if len(keys) < 2:
        raise ValueError("At least two query donors required for bootstrap")
    rng = np.random.default_rng(20261113)
    bootstrap = {method: [] for method in methods}
    for _ in range(n_boot):
        idx = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        for method in methods:
            bootstrap[method].append(_scores(y[idx], predictions[method][idx], k)[0]["macro_f1"])
    intervals = {method: np.quantile(values, [0.025, 0.975]).tolist() for method, values in bootstrap.items()}
    delta = np.asarray(bootstrap[methods[0]]) - np.asarray(bootstrap[methods[1]])
    return intervals, np.quantile(delta, [0.025, 0.975]).tolist()


def _plots(summary, directory, methods=METHODS):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not summary:
        return
    frame = pd.DataFrame(summary)
    for task, values in frame.groupby("task", sort=False):
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        for method, color in zip(methods, ["#2a78d6", "#1baf7a"]):
            method_frame = values[values.method == method]
            grouped = method_frame.groupby("support_donors_requested").macro_f1
            means, minimum, maximum = grouped.mean(), grouped.min(), grouped.max()
            ax.plot(means.index, means.values, "o-", color=color, label=method)
            ax.fill_between(means.index, minimum.values, maximum.values, color=color, alpha=0.13)
        ax.set(
            xlabel="Labeled Thai support donors",
            ylabel="Thai query macro-F1",
            ylim=(0, 1.02),
            title=f"{task}: frozen features, donor-held-out query",
        )
        ax.set_xticks([0, 1, 5, 20])
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        fig.text(
            0.02, 0.01, "Band: range across support draws; source representation held fixed.", fontsize=8
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(directory / f"{task}_adaptation.png", dpi=170)
        plt.close(fig)


def run_diagnostics(
    fine_obs,
    E_fine,
    X_fine,
    var_fine,
    out_dir,
    *,
    support_budgets=(0, 1, 5, 20),
    seeds=(0, 1, 2),
    n_boot=200,
    n_hvg=2000,
    n_pcs=50,
    max_iter=500,
    expected_thai_counts=(35, 6, 18),
    task_names=None,
    representation="pca",
):
    """Run the five predefined tasks, recording skips without reducing class sets.

    ``expected_thai_counts`` is train/val/test for the complete cached AIDA input.
    Use None for synthetic cohorts with different donor counts.
    Returns DataFrames for summary, per_class, comparisons and skipped_tasks.
    """
    import torch
    from sklearn.metrics import confusion_matrix

    if representation not in {"pca", "scvi"}:
        raise ValueError("representation must be pca or scvi")
    reference = "scVI+LR" if representation == "scvi" else "PCA+LR"
    methods = ("scGPT+LR", reference)
    task_names = list(TASKS) if task_names is None else list(task_names)
    if not task_names or len(set(task_names)) != len(task_names) or set(task_names) - set(TASKS):
        raise ValueError("Choose unique predefined diagnostic task names")
    selected_tasks = {name: TASKS[name] for name in task_names}

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if n_boot < 2:
        raise ValueError("At least two bootstrap draws are required")
    required = ["author_cell_type", "Annotation_Level4", "donor_id", "population", "split"]
    missing = sorted(set(required) - set(fine_obs.columns))
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    obs = fine_obs.copy().reset_index(drop=True)
    obs["input_row"] = np.arange(len(obs))
    for column in ["donor_id", "population", "split"]:
        if obs[column].isna().any():
            raise ValueError(f"Missing {column}")
        obs[column] = obs[column].astype(str)
    if not set(obs.split).issubset({"train", "val", "test"}):
        raise ValueError("Unexpected split names")
    if isinstance(var_fine, pd.DataFrame):
        genes = var_fine.feature_name.to_numpy() if "feature_name" in var_fine else var_fine.index.to_numpy()
    else:
        genes = np.asarray(var_fine)
    genes = np.asarray(genes).astype(str)
    if genes.ndim != 1 or len(np.unique(genes)) != len(genes):
        raise ValueError("Feature names must be unique and one-dimensional")
    E = np.asarray(E_fine, dtype=np.float32)
    X = sp.csr_matrix(X_fine, dtype=np.float32)
    if E.ndim != 2 or E.shape[0] != len(obs) or X.shape != (len(obs), len(genes)):
        raise ValueError("Metadata, embedding and count matrix dimensions disagree")
    if not np.isfinite(E).all():
        raise ValueError("Non-finite scGPT embedding")
    for start in range(0, X.nnz, 5_000_000):
        data = X.data[start : start + 5_000_000]
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("Counts contain negative or non-finite values")
        if not np.allclose(data, np.rint(data), atol=1e-4):
            raise ValueError("X_fine must contain raw counts, not log-normalised values")
    # Donors, rather than individual cells, must have exactly one split/population.
    donor_meta = obs.groupby("donor_id")[["population", "split"]].nunique()
    if (donor_meta != 1).any().any():
        raise ValueError("A donor spans multiple splits or populations")
    if "soma_joinid" in obs and obs.soma_joinid.duplicated().any():
        raise ValueError("Duplicate Census cell identifiers")
    thai = obs.population.eq("Thai")
    thai_counts = {
        part: int(obs.loc[thai & obs.split.eq(part), "donor_id"].nunique())
        for part in ["train", "val", "test"]
    }
    if expected_thai_counts is not None and tuple(thai_counts.values()) != tuple(expected_thai_counts):
        raise ValueError(f"Original Thai donor split changed: {thai_counts}")
    support_pool = sorted(obs.loc[thai & obs.split.eq("train"), "donor_id"].unique())
    if not support_budgets or min(support_budgets) < 0 or max(support_budgets) > len(support_pool):
        raise ValueError("Support donor budget exceeds the original Thai training donor pool")
    budgets = sorted({int(k) for k in support_budgets})
    if not seeds:
        raise ValueError("At least one support seed is required")
    source = obs.population.isin(SOURCE_POPULATIONS)
    if "dataset" in obs and (obs.loc[source | thai, "dataset"].astype(str) != "AIDA").any():
        raise ValueError("Non-AIDA cells entered the source or query")
    source_train = (source & obs.split.eq("train")).to_numpy()
    source_val = (source & obs.split.eq("val")).to_numpy()
    query = (thai & obs.split.eq("test")).to_numpy()
    if not source_train.any() or not source_val.any() or not query.any():
        raise ValueError("Missing source train/validation or Thai query cells")
    id_columns = [
        c
        for c in ["input_row", "soma_joinid", "observation_joinid", "donor_id", "population", "split"]
        if c in obs
    ]
    obs[id_columns].to_csv(directory / "input_rows.csv", index=False)
    support_draws = {
        int(seed): np.random.default_rng(seed).permutation(support_pool).tolist() for seed in seeds
    }
    _json(directory / "support_donor_draws.json", support_draws)
    config = {
        "tasks": selected_tasks,
        "source_populations": SOURCE_POPULATIONS,
        "support_budgets": budgets,
        "seeds": list(seeds),
        "n_boot": n_boot,
        "hvg_count_requested": n_hvg,
        "pc_count_requested": n_pcs,
        "max_iter": max_iter,
        "l2_grid": [1e-4, 1e-3, 1e-2],
        "thai_donor_counts": thai_counts,
        "preprocessing_fit": f"source training only, {representation}/HVG representation fixed for every support draw",
        "representation": representation,
        "probe_standardisation_fit": "source training plus permitted Thai support only",
        "class_weights": "source training class frequencies; fixed across budgets and methods",
        "validation": "non-Thai source validation donors only",
        "encoder": "cached frozen scGPT; no encoder fine-tuning",
        "metric": "macro over the predefined complete task label set; zero_division=0",
        "bootstrap": "paired query-donor resampling, seed=20261113",
        "embedding_shape": list(E.shape),
        "raw_count_shape": list(X.shape),
        "input_row_hash": hashlib.sha256(obs[id_columns].to_csv(index=False).encode()).hexdigest(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "torch", "scanpy", "scipy", "scikit-learn", "anndata"]
        },
    }
    _json(directory / "config.json", config)
    counts, summary, per_class, comparisons, skipped = [], [], [], [], []

    def persist():
        for filename, rows in [
            ("summary.csv", summary),
            ("per_class.csv", per_class),
            ("comparisons.csv", comparisons),
            ("skipped_tasks.csv", skipped),
            ("class_support.csv", counts),
        ]:
            _csv(directory / filename, rows)

    for task, (column, labels) in selected_tasks.items():
        started = time.time()
        print(f"\n[{task}] Checking {len(labels)} predefined classes", flush=True)
        task_dir = directory / task
        task_dir.mkdir(exist_ok=True)
        label_values = obs[column].astype(str)
        eligible = label_values.isin(labels).to_numpy()
        for population in SOURCE_POPULATIONS + ["Thai"]:
            for part in ["train", "val", "test"]:
                for label in labels:
                    mask = obs.population.eq(population) & obs.split.eq(part) & label_values.eq(label)
                    counts.append(
                        {
                            "task": task,
                            "label": label,
                            "population": population,
                            "split": part,
                            "cells": int(mask.sum()),
                            "donors": int(obs.loc[mask, "donor_id"].nunique()),
                        }
                    )
        failures = []
        for scope, mask in [("source_train", source_train), ("Thai_query", query)]:
            absent = [label for label in labels if not (mask & label_values.eq(label).to_numpy()).any()]
            if absent:
                failures.append(f"{scope} missing labels {absent}")
        if not (eligible & source_val).any():
            failures.append("No labeled source validation cells")
        if failures:
            reason = "; ".join(failures)
            print(f"[{task}] SKIPPED: {reason}", flush=True)
            skipped.append({"task": task, "reason": reason, "classes": "|".join(labels)})
            persist()
            continue
        rows = np.flatnonzero(eligible)
        task_obs = obs.iloc[rows].reset_index(drop=True)
        y = pd.Categorical(task_obs[column].astype(str), categories=labels).codes.astype(np.int64)
        tr, va, te = source_train[rows], source_val[rows], query[rows]
        source_donors = set(task_obs.loc[tr, "donor_id"])
        val_donors = set(task_obs.loc[va, "donor_id"])
        query_donors = set(task_obs.loc[te, "donor_id"])
        if source_donors & val_donors or source_donors & query_donors or val_donors & query_donors:
            raise AssertionError("Donor leakage in task masks")
        print(f"[{task}] Source train={tr.sum()}, val={va.sum()}, Thai query={te.sum()}", flush=True)
        if representation == "scvi":
            from source_scvi import fit_source_scvi

            Z, representation_info = fit_source_scvi(
                X[rows], tr, genes, task_dir, n_hvg=n_hvg, row_ids=task_obs.soma_joinid.to_numpy()
            )
        else:
            Z, representation_info = _source_pca(X[rows], tr, genes, task_dir, n_hvg=n_hvg, n_pcs=n_pcs)
        _json(
            task_dir / f"{representation}_provenance.json",
            {
                **representation_info,
                "source_train_donors": sorted(source_donors),
                "query_donors": sorted(query_donors),
                "labels": labels,
            },
        )
        representations = {"scGPT+LR": E[rows], reference: Z}
        frequencies = np.bincount(y[tr], minlength=len(labels)).astype(float)
        class_weights = frequencies.sum() / (len(labels) * frequencies)
        repetitions = [(0, -1)] if 0 in budgets else []
        repetitions += [(k, int(seed)) for seed in seeds for k in budgets if k > 0]
        for k, seed in repetitions:
            selected = [] if k == 0 else support_draws[seed][:k]
            support = task_obs.donor_id.isin(selected).to_numpy()
            fit = tr | support
            fit_donors = set(task_obs.loc[fit, "donor_id"])
            if fit_donors & (query_donors | val_donors) or (support & (va | te)).any():
                raise AssertionError("Support donors overlap validation or query")
            if selected and not set(selected).issubset(set(support_pool)):
                raise AssertionError("Support selection escaped original Thai training donors")
            predictions, probability, run_metrics, fitting = {}, {}, {}, {}
            for method, features in representations.items():
                print(f"[{task}] k={k} seed={seed} {method}; support cells={support.sum()}", flush=True)
                predict, diagnostics = _fit_probe(
                    features[fit],
                    y[fit],
                    features[va],
                    y[va],
                    class_weights,
                    device=config["device"],
                    max_iter=max_iter,
                )
                probability[method] = predict(features[te])
                predictions[method] = probability[method].argmax(1)
                run_metrics[method], detail = _scores(y[te], predictions[method], len(labels))
                fitting[method] = diagnostics
                precision, recall, f1, query_support = detail
                for index, label in enumerate(labels):
                    per_class.append(
                        {
                            "task": task,
                            "method": method,
                            "support_donors_requested": k,
                            "support_seed": seed,
                            "label": label,
                            "precision": precision[index],
                            "recall": recall[index],
                            "f1": f1[index],
                            "query_cells": int(query_support[index]),
                            "query_positive_donors": int(
                                task_obs.loc[te & (y == index), "donor_id"].nunique()
                            ),
                            "source_train_cells": int((tr & (y == index)).sum()),
                            "support_cells": int((support & (y == index)).sum()),
                            "support_positive_donors": int(
                                task_obs.loc[support & (y == index), "donor_id"].nunique()
                            ),
                        }
                    )
                cm = confusion_matrix(y[te], predictions[method], labels=np.arange(len(labels)))
                pd.DataFrame(cm, index=labels, columns=labels).to_csv(
                    task_dir / f"confusion_k{k}_seed{seed}_{method.replace('+', '_')}.csv",
                    index_label="truth",
                )
            intervals, delta_interval = _paired_bootstrap(
                y[te], predictions, task_obs.loc[te, "donor_id"], len(labels), n_boot=n_boot, methods=methods
            )
            for method in methods:
                summary.append(
                    {
                        "task": task,
                        "method": method,
                        "support_donors_requested": k,
                        "support_seed": seed,
                        "support_donors_with_task_cells": int(task_obs.loc[support, "donor_id"].nunique()),
                        "support_cells": int(support.sum()),
                        "source_train_cells": int(tr.sum()),
                        "source_val_cells": int(va.sum()),
                        "query_cells": int(te.sum()),
                        "query_donors": len(query_donors),
                        **run_metrics[method],
                        "macro_f1_lo": intervals[method][0],
                        "macro_f1_hi": intervals[method][1],
                        "chosen_l2": fitting[method]["chosen_l2"],
                        "validation_macro_f1": fitting[method]["validation_macro_f1"],
                    }
                )
            comparisons.append(
                {
                    "task": task,
                    "support_donors_requested": k,
                    "support_seed": seed,
                    f"delta_macro_f1_scgpt_minus_{representation}": run_metrics[methods[0]]["macro_f1"]
                    - run_metrics[methods[1]]["macro_f1"],
                    "delta_lo": delta_interval[0],
                    "delta_hi": delta_interval[1],
                }
            )
            _json(task_dir / f"fit_k{k}_seed{seed}.json", {"support_donors": selected, "methods": fitting})
            np.savez_compressed(
                task_dir / f"predictions_k{k}_seed{seed}.npz",
                input_rows=rows[te],
                labels=np.asarray(labels),
                y_true=y[te],
                scgpt_proba=probability[methods[0]],
                **{f"{representation}_proba": probability[methods[1]]},
            )
            persist()
            print(
                f"[{task}] k={k} seed={seed}: scGPT F1={run_metrics[methods[0]]['macro_f1']:.4f}; "
                f"{reference} F1={run_metrics[methods[1]]['macro_f1']:.4f}",
                flush=True,
            )
        _plots(summary, directory, methods)
        print(f"[{task}] Finished in {(time.time() - started) / 60:.1f} min", flush=True)
    persist()
    _plots(summary, directory, methods)
    _json(
        directory / "completion.json",
        {
            "completed": True,
            "evaluated_tasks": sorted({r["task"] for r in summary}),
            "skipped_tasks": skipped,
            "summary_rows": len(summary),
        },
    )
    return {
        "summary": pd.DataFrame(summary),
        "per_class": pd.DataFrame(per_class),
        "comparisons": pd.DataFrame(comparisons),
        "skipped_tasks": pd.DataFrame(skipped),
    }
