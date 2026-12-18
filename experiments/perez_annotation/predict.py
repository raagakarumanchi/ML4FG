"""Fit matched single-population probe pairs on the verified Perez PBMC cohort.

python predict.py COHORT_DIR pca
python predict.py COHORT_DIR scgpt --model-dir CHECKPOINT [--device cuda]

Use the scGPT environment from the lupus baseline and scikit-learn.
Inputs are the builder's cohort.json and private/{cells.csv,genes.csv,raw_counts.npz}.
Predictions and the frozen-cell cache remain inside the private directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

VERSION = "c55dc602-d168-4d15-acc1-5de4f2f5d551"
CHECKPOINT = {
    "args.json": "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    "vocab.json": "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
    "best_model.pt": "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
}
SCGPT_COMMIT = "cebd6fae655b9c585a4807daa3ac31bb764f06b4"
ARMS = {"cross_group": "cross", "within_group": "within"}
PENALTIES = (1e-4, 1e-3, 1e-2)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_cohort(cells, labels):
    required = {"donor_id", "cell_id", "role", "population", "disease", "label", "source_row"}
    if not required.issubset(cells.columns) or cells[list(required)].isna().any().any():
        raise ValueError("The private cell manifest is incomplete.")
    if not cells.cell_id.is_unique or not cells.source_row.is_unique:
        raise ValueError("Cells must be unique across all roles.")
    donors = cells[["role", "population", "disease", "donor_id"]].drop_duplicates()
    if not donors.donor_id.is_unique:
        raise ValueError("Donors cross roles or have conflicting metadata.")
    roles = {"cross_train", "within_train", "cross_val", "within_val", "query"}
    if set(cells.role) != roles or len(labels) < 2:
        raise ValueError("Unexpected cohort roles or number of labels.")
    for role, part in cells.groupby("role"):
        pop = "European American" if role.startswith("cross_") else "Asian"
        if set(part.population) != {pop} or set(part.label) != set(labels):
            raise ValueError(f"Unexpected population or label coverage in {role}.")
    for split in ("train", "val"):
        left, right = "cross_" + split, "within_" + split
        for frame, key in ((donors, "disease"), (cells, "label")):
            counts = pd.crosstab(frame[key], frame.role)
            if not counts[left].equals(counts[right]):
                raise ValueError(f"Unequal {key} budgets in {split}.")


def inputs(root):
    manifest = json.loads((root / "cohort.json").read_text())
    if manifest["dataset_version"] != VERSION:
        raise ValueError("The source dataset version differs from the cohort protocol.")
    private = root / "private"
    for name in ("raw_counts.npz", "cells.csv", "genes.csv"):
        if digest(private / name) != manifest["file_sha256"][name]:
            raise ValueError(f"Frozen cohort checksum failed for {name}.")
    cells = pd.read_csv(private / "cells.csv", dtype={"cell_id": str, "donor_id": str}, keep_default_na=False)
    genes = pd.read_csv(private / "genes.csv", keep_default_na=False)
    labels = np.asarray(sorted(manifest["labels"]))
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate label in cohort manifest.")
    check_cohort(cells, labels)
    raw = sparse.load_npz(private / "raw_counts.npz").tocsr()
    if raw.shape != (len(cells), len(genes)) or not np.isfinite(raw.data).all() or (raw.data < 0).any():
        raise ValueError("Counts and the row/column manifests disagree.")
    if not np.equal(raw.data, np.floor(raw.data)).all() or (raw.sum(axis=1).A1 <= 0).any():
        raise ValueError("Every selected cell must have positive library size and integer counts.")
    return cells, labels, raw, genes


def fit_probe(features, cells, labels, split):
    train, val = (cells.role.eq(split + "_" + part).to_numpy() for part in ("train", "val"))
    X = features.astype("float64", copy=False)
    mean, sd = X[train].mean(axis=0), X[train].std(axis=0) + 1e-6
    x_train = (X[train] - mean) / sd
    x_val = (X[val] - mean) / sd
    y_train, y_val = cells.label.to_numpy()[train], cells.label.to_numpy()[val]
    choices, best = [], None
    for penalty in PENALTIES:
        # The broad annotation benchmark minimizes class-weighted MEAN
        # cross-entropy + penalty * ||W||^2. The sklearn L2 coefficient is
        # 1/(2*C*sum(sample_weights)), and balanced weights sum to n_train.
        # sklearn's binary coefficient is W1-W0. Under the two-output
        # softmax optimum W1=-W0, its squared penalty therefore halves.
        factor = 1 if len(labels) == 2 else 2
        model = LogisticRegression(
            C=1 / (factor * len(y_train) * penalty),
            class_weight="balanced",
            solver="lbfgs",
            tol=1e-8,
            max_iter=5000,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x_train, y_train)
        value = float(f1_score(y_val, model.predict(x_val), labels=labels, average="macro", zero_division=0))
        choices.append({"l2": penalty, "validation_macro_f1": value, "n_iter": int(model.n_iter_.max())})
        if best is None or value > best[0]:
            best = value, penalty, model
    x_query = (X[cells.role.eq("query").to_numpy()] - mean) / sd
    return best[2].predict(x_query), {"selected_l2": best[1], "validation": choices}


def pca_features(raw, train):
    import anndata
    import scanpy as sc
    from sklearn.decomposition import PCA

    # Gene eligibility, dispersion statistics, PCs and later feature scaling
    # are fitted independently on the corresponding arm's training cells.
    x = raw.astype(np.float32)
    x = x.multiply((1e4 / np.asarray(x.sum(axis=1)).ravel())[:, None]).tocsr()
    np.log1p(x.data, out=x.data)
    available = np.flatnonzero(np.asarray((x[train] > 0).sum(axis=0)).ravel() > 0)
    tr = anndata.AnnData(X=x[train][:, available])
    hvg = sc.pp.highly_variable_genes(
        tr, n_top_genes=min(2000, len(available) - 1), flavor="seurat", inplace=False
    )
    columns = available[hvg.highly_variable.to_numpy()]
    reducer = PCA(
        n_components=min(50, len(columns), int(train.sum()) - 1), svd_solver="randomized", random_state=0
    )
    reducer.fit(x[train][:, columns].toarray())
    features = np.concatenate(
        [reducer.transform(x[i : i + 2000, columns].toarray()) for i in range(0, x.shape[0], 2000)]
    ).astype(np.float32)
    return features, {
        "selected_genes": len(columns),
        "principal_components": int(reducer.n_components_),
        "hvg_column_indices_sha256": hashlib.sha256(columns.astype("<i8").tobytes()).hexdigest(),
    }


def frozen_embeddings(raw, cells, genes, model_dir, private, device=None):
    import anndata
    import torch

    direct = metadata.distribution("scgpt").read_text("direct_url.json")
    if not direct or json.loads(direct).get("vcs_info", {}).get("commit_id") != SCGPT_COMMIT:
        raise ValueError("Install scGPT at the pinned project commit.")
    for name, expected in CHECKPOINT.items():
        if digest(model_dir / name) != expected:
            raise ValueError(f"Unexpected pretrained model file: {name}.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from embed_missing_scgpt import embed_new_cells

    obs = cells[["cell_id", "donor_id", "source_row"]].copy()
    obs.index = obs.cell_id.astype(str)
    # Original Ensembl rows include duplicated symbols outside the scGPT
    # vocabulary. Only symbols that actually enter the encoder must be unique.
    vocab = json.loads((model_dir / "vocab.json").read_text())
    keep = genes.feature_name.isin(vocab).to_numpy()
    var = genes.loc[keep].set_index("feature_name", drop=False)
    if not var.index.is_unique or not len(var):
        raise ValueError("Overlapping scGPT symbols are duplicated or absent.")
    mapped = raw[:, keep].tocsr()
    mapped.eliminate_zeros()
    expressed = np.diff(mapped.indptr)
    if np.any(expressed == 0):
        raise ValueError("At least one cell has zero mapped expressed genes.")
    adata = anndata.AnnData(X=mapped, obs=obs, var=var)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    features = embed_new_cells(
        adata,
        model_dir,
        private / "frozen_embeddings",
        row_id_column="source_row",
        batch_size=64,
        chunk=2000,
        max_seq_len=1200,
        seed=0,
        device=device,
    )
    return features, {
        "model_sha256": CHECKPOINT,
        "scgpt_commit": SCGPT_COMMIT,
        "max_tokens": 1200,
        "source_features": len(genes),
        "vocabulary_features": len(var),
        "min_expressed_vocabulary_genes": int(expressed.min()),
        "expressed_vocabulary_genes_median": float(np.median(expressed)),
        "cells_above_1199_mapped_genes": int((expressed > 1199).sum()),
        "device": device,
    }


def paired_scores(paired, labels, replicates=2000, seed=0):
    """Pool cell counts after resampling the same query donors for both models."""
    donors, groups = pd.factorize(paired.donor_id, sort=True)
    truth = pd.Categorical(paired.label, categories=labels).codes
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(groups), size=(replicates, len(groups)))

    def pooled_f1(predictions):
        calls = pd.Categorical(predictions, categories=labels).codes
        if np.any(calls < 0) or np.any(truth < 0):
            raise ValueError("Unexpected cell label.")
        # F1 per class = 2 x correct / (true count + predicted count).
        totals = np.zeros((len(groups), len(labels), 2), dtype=np.int64)
        np.add.at(totals[:, :, 0], (donors, truth), 2 * (truth == calls))
        np.add.at(totals[:, :, 1], (donors, truth), 1)
        np.add.at(totals[:, :, 1], (donors, calls), 1)
        counts = np.vstack((totals.sum(axis=0, keepdims=True), totals[samples].sum(axis=1)))
        return (counts[:, :, 0] / np.maximum(counts[:, :, 1], 1)).mean(axis=1)

    cross = pooled_f1(paired.cross_group)
    within = pooled_f1(paired.within_group)
    delta = within - cross
    return {
        "test_donors": len(groups),
        "test_cells": len(paired),
        "shared_labels": len(labels),
        "cross_group_macro_f1": float(cross[0]),
        "within_group_macro_f1": float(within[0]),
        "within_minus_cross": float(delta[0]),
        "paired_donor_bootstrap_95_interval": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        "bootstrap_replicates": replicates,
        "seed": seed,
    }


def run(root, method, model_dir=None, device=None):
    root = Path(root)
    cells, labels, raw, genes = inputs(root)
    private = root / "private"
    results = root / method
    paired = cells.loc[cells.role.eq("query"), ["donor_id", "cell_id", "label"]].copy()
    detail = {}
    if method == "scgpt":
        features, common = frozen_embeddings(raw, cells, genes, Path(model_dir), private, device)
    elif method != "pca":
        raise ValueError(f"Unknown representation {method}.")
    for column, arm in ARMS.items():
        if method == "pca":
            features, common = pca_features(raw, cells.role.eq(arm + "_train").to_numpy())
        if not np.isfinite(features).all() or features.shape[0] != len(cells):
            raise ValueError("Invalid features before probe fitting.")
        paired[column], head = fit_probe(features, cells, labels, arm)
        detail[column] = {**head, **common}
    summary = paired_scores(paired, labels)
    per_label = pd.DataFrame(
        {"label": labels, "query_cells": paired.label.value_counts().reindex(labels).to_numpy()}
    )
    for col in ARMS:
        per_label[col + "_f1"] = f1_score(
            paired.label, paired[col], labels=labels, average=None, zero_division=0
        )
        if not np.isclose(per_label[col + "_f1"].mean(), summary[col + "_macro_f1"], rtol=0, atol=1e-12):
            raise ValueError("Independent per-label scores disagree with the pooled score.")
    package_names = ["numpy", "pandas", "scipy", "scikit-learn", "anndata"]
    package_names += ["scanpy"] if method == "pca" else ["scgpt", "torch"]
    summary.update(
        method=method,
        arms=detail,
        library_versions={k: metadata.version(k) for k in package_names},
        protocol={
            "bootstrap_unit": "query donor",
            "shared_query": True,
            "l2_grid": PENALTIES,
            "weighting": "class-balanced within training split",
            "seed": 0,
        },
        cohort_sha256=digest(root / "cohort.json"),
        code_sha256=digest(__file__),
    )
    with TemporaryDirectory(dir=root) as staging:
        stage = Path(staging)
        paired.to_csv(stage / "predictions.csv", index=False)
        per_label.to_csv(stage / "per_label_f1.csv", index=False)
        summary["paired_predictions_sha256"] = digest(stage / "predictions.csv")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        results.mkdir(exist_ok=True)
        (stage / "predictions.csv").replace(private / (method + "_paired_predictions.csv"))
        (stage / "per_label_f1.csv").replace(results / "per_label_f1.csv")
        (stage / "summary.json").replace(results / "summary.json")
    print(
        f"Cross-group F1 {summary['cross_group_macro_f1']:.5f}, "
        f"within-group F1 {summary['within_group_macro_f1']:.5f}"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort_dir", type=Path)
    p.add_argument("method", choices=["scgpt", "pca"])
    p.add_argument("--model-dir", type=Path)
    p.add_argument(
        "--device", choices=["cuda", "mps", "cpu"], help="Default: CUDA when available, otherwise CPU."
    )
    args = p.parse_args()
    if args.method == "scgpt" and args.model_dir is None:
        p.error("Supply --model-dir for the pretrained checkpoint.")
    with threadpool_limits(limits=2):
        run(args.cohort_dir, args.method, args.model_dir, args.device)
