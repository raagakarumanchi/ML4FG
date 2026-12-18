"""Source-trained scVI embeddings for AIDA subtype and lupus classification.

HVG selection and the scVI fit inspect source training rows only. The fitted
encoder subsequently maps every row without updating weights or batch statistics.
No biological labels, donor covariates, population covariates or query adaptation
are passed to scVI. Returns ``(latent_means, provenance)``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

SCVI_PACKAGE = "scvi-tools==1.5.2"


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def _hash_arrays(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(list(array.shape)).encode())
        raw = memoryview(array).cast("B")
        for start in range(0, len(raw), 8_000_000):
            digest.update(raw[start : start + 8_000_000])
    return digest.hexdigest()


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8_000_000), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_hash(model):
    """Include batch-normalisation buffers when checking frozen inference."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.module.state_dict().items()):
        digest.update(name.encode())
        digest.update(_hash_arrays(tensor.detach().cpu().numpy()).encode())
    return digest.hexdigest()


def fit_source_scvi(
    X,
    source_train,
    genes,
    directory,
    *,
    n_hvg=2000,
    n_latent=30,
    batch_size=1024,
    max_epochs=None,
    seed=0,
    row_ids=None,
):
    """Fit a negative binomial scVI model and encode rows in input order.

    ``X`` must be raw nonnegative integral counts. ``source_train`` is a boolean
    mask for permitted training cells. Ten percent of those cells are held out
    internally for unsupervised early stopping; external validation/query donors
    never enter that split. The representation remains fixed across all support
    budgets. Cache identity includes full CSR contents, row IDs, feature order,
    training mask, configuration and package versions, rather than shape alone.
    """
    import anndata as ad
    import scanpy as sc
    import scvi
    import torch
    from threadpoolctl import threadpool_limits

    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    X.sum_duplicates()
    X.sort_indices()
    train_mask = np.asarray(source_train)
    if train_mask.dtype != np.bool_ or train_mask.shape != (X.shape[0],):
        raise ValueError("source_train must be a boolean mask with one entry per input row")
    if train_mask.sum() < 10 or not (~train_mask).any():
        raise ValueError("scVI needs at least ten source training cells and held-out rows")
    genes = np.asarray(genes).astype(str)
    if genes.shape != (X.shape[1],) or len(np.unique(genes)) != len(genes):
        raise ValueError("genes must be unique and match the raw-count column order")
    ids = np.arange(X.shape[0]).astype(str) if row_ids is None else np.asarray(row_ids).astype(str)
    if ids.shape != (X.shape[0],) or len(np.unique(ids)) != len(ids):
        raise ValueError("row_ids must be unique and match the raw-count row order")
    if any(int(value) != value or value < 1 for value in [n_hvg, n_latent, batch_size]):
        raise ValueError("HVG count, latent count and batch size must be positive integers")
    if max_epochs is not None and (int(max_epochs) != max_epochs or max_epochs < 1):
        raise ValueError("max_epochs must be None or a positive integer")
    for start in range(0, X.nnz, 5_000_000):
        data = X.data[start : start + 5_000_000]
        if (
            not np.isfinite(data).all()
            or (data < 0).any()
            or not np.allclose(data, np.rint(data), atol=1e-4, rtol=0)
        ):
            raise ValueError("scVI requires finite nonnegative raw integral counts")
    total = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    if (total <= 0).any():
        raise ValueError("Raw count matrix contains zero-library cells")
    epochs = (
        int(max_epochs)
        if max_epochs is not None
        else max(1, min(400, round(400 * 20_000 / train_mask.sum())))
    )
    versions = {
        name: importlib.metadata.version(name)
        for name in ["scvi-tools", "torch", "lightning", "scanpy", "anndata", "numpy", "scipy", "pandas"]
    }
    identity = {
        "schema": 1,
        "raw_shape": list(X.shape),
        "raw_sha256": _hash_arrays(X.data, X.indices, X.indptr),
        "row_ids_sha256": _hash_arrays(ids),
        "genes_sha256": _hash_arrays(genes),
        "source_train_sha256": _hash_arrays(train_mask),
        "n_hvg_requested": int(n_hvg),
        "n_latent": int(n_latent),
        "n_hidden": 128,
        "n_layers": 1,
        "dropout_rate": 0.1,
        "gene_likelihood": "nb",
        "dispersion": "gene",
        "latent_distribution": "normal",
        "use_observed_lib_size": True,
        "batch_key": None,
        "labels_key": None,
        "batch_size": int(batch_size),
        "max_epochs": epochs,
        "seed": int(seed),
        "train_size": 0.9,
        "early_stopping": True,
        "early_stopping_patience": 45,
        "early_stopping_monitor": "elbo_validation",
        "precision": "32-true",
        "versions": versions,
        "python": platform.python_version(),
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(directory) / f"scvi_{fingerprint[:20]}"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    latent_path = cache / "latent_means.npy"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") != identity or manifest.get("fingerprint") != fingerprint:
            raise ValueError("scVI cache manifest does not match current input identity")
        if manifest.get("completed"):
            for relative, expected in manifest["artifact_sha256"].items():
                path = cache / relative
                if not path.is_file() or _hash_file(path) != expected:
                    raise ValueError(f"scVI cache artifact failed content verification: {relative}")
            Z = np.load(latent_path, allow_pickle=False)
            if Z.shape != (len(ids), n_latent) or not np.isfinite(Z).all():
                raise ValueError("Cached scVI latent means have invalid shape or values")
            info = dict(manifest["provenance"])
            info["cache_reused"] = True
            print(f"[scVI] Reused verified source model and {Z.shape} latent means", flush=True)
            return Z, info
    started = time.time()
    _json(manifest_path, {"fingerprint": fingerprint, "identity": identity, "completed": False})
    # The per-cell library denominator uses all raw genes, exactly as in the
    # previous baseline. All fitted feature statistics use source training only.
    detected = np.flatnonzero(np.asarray((X[train_mask] > 0).sum(axis=0)).ravel() > 0)
    if len(detected) < 2:
        raise ValueError("Fewer than two genes detected in source training cells")
    normalised = X[train_mask][:, detected].multiply((1e4 / total[train_mask])[:, None]).tocsr()
    np.log1p(normalised.data, out=normalised.data)
    with threadpool_limits(limits=1):
        hv = sc.pp.highly_variable_genes(
            ad.AnnData(normalised), n_top_genes=min(int(n_hvg), len(detected)), flavor="seurat", inplace=False
        )
    columns = detected[hv.highly_variable.to_numpy(dtype=bool)]
    if len(columns) < 2:
        raise ValueError("Fewer than two source-selected HVGs")
    full = ad.AnnData(
        X=X[:, columns].copy(),
        obs=pd.DataFrame(index=pd.Index(ids, name="row_id")),
        var=pd.DataFrame(index=pd.Index(genes[columns], name="gene")),
    )
    if (np.asarray(full.X.sum(1)).ravel() <= 0).any():
        raise ValueError("A cell has no counts in the source-selected HVGs")
    training = full[train_mask].copy()
    scvi.settings.seed = int(seed)
    scvi.settings.dl_num_workers = 0
    scvi.model.SCVI.setup_anndata(training)
    model = scvi.model.SCVI(
        training,
        n_hidden=128,
        n_latent=int(n_latent),
        n_layers=1,
        dropout_rate=0.1,
        gene_likelihood="nb",
        dispersion="gene",
        latent_distribution="normal",
        use_observed_lib_size=True,
    )
    print(
        f"[scVI] Fitting source-only: {training.n_obs:,} cells, {training.n_vars:,} HVGs; "
        f"max_epochs={epochs}, latent={n_latent}",
        flush=True,
    )
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(2, previous_threads))
        with threadpool_limits(limits=1):
            model.train(
                max_epochs=epochs,
                batch_size=int(batch_size),
                train_size=0.9,
                validation_size=0.1,
                early_stopping=True,
                early_stopping_patience=45,
                early_stopping_monitor="elbo_validation",
                check_val_every_n_epoch=1,
                accelerator="gpu" if torch.cuda.is_available() else "cpu",
                devices=1,
                precision="32-true",
                default_root_dir=str(cache / "logs"),
            )
        train_local = np.asarray(model.train_indices, dtype=np.int64)
        validation_local = np.asarray(model.validation_indices, dtype=np.int64)
        test_local = np.asarray(model.test_indices, dtype=np.int64)
        combined = np.concatenate([train_local, validation_local, test_local])
        if len(np.unique(combined)) != training.n_obs or not np.array_equal(
            np.sort(combined), np.arange(training.n_obs)
        ):
            raise AssertionError("scVI's internal split does not partition only source training cells")
        input_training_rows = np.flatnonzero(train_mask)
        np.savez_compressed(
            cache / "source_setup.npz",
            hvg_columns=columns,
            genes=genes[columns],
            row_ids=ids,
            source_train_rows=input_training_rows,
            fit_rows=input_training_rows[train_local],
            early_stopping_rows=input_training_rows[validation_local],
            internal_test_rows=input_training_rows[test_local],
        )
        pd.DataFrame({"row_id": ids, "source_train": train_mask}).to_csv(cache / "rows.csv", index=False)
        for name, history in model.history.items():
            if not str(name).replace("_", "").isalnum():
                raise ValueError("Unexpected scVI history metric name")
            pd.DataFrame(history).to_csv(cache / f"history_{name}.csv", index_label="epoch")
        model.module.eval()
        before = _parameter_hash(model)
        # get_latent_representation transfers the schema to held-out data only;
        # no setup_anndata/full fit, scArches query training, or gradient steps.
        Z = model.get_latent_representation(full, give_mean=True, batch_size=8192).astype(np.float32)
        after = _parameter_hash(model)
        if before != after:
            raise AssertionError("scVI weights or running statistics changed during held-out encoding")
        if Z.shape != (X.shape[0], int(n_latent)) or not np.isfinite(Z).all():
            raise FloatingPointError("scVI produced invalid latent means")
        model.save(str(cache / "model"), overwrite=True, save_anndata=False)
        np.save(latent_path, Z, allow_pickle=False)
        history = model.history.get("elbo_validation")
        validation_values = np.asarray(history).ravel() if history is not None else np.array([])
        epochs_run = len(history) if history is not None else int(model.trainer.current_epoch)
        info = {
            "source_train_cells": int(train_mask.sum()),
            "hvg_count": len(columns),
            "hvg_columns": columns.tolist(),
            "n_latent": int(n_latent),
            "basis_scope": "source training donors only; fixed across support budgets",
            "training_labels_used": False,
            "batch_key": None,
            "internal_fit_cells": len(train_local),
            "internal_early_stopping_cells": len(validation_local),
            "max_epochs": epochs,
            "epochs_run": epochs_run,
            "reached_max_epochs": epochs_run >= epochs,
            "validation_elbo_final": float(validation_values[-1]) if len(validation_values) else None,
            "validation_elbo_min": float(validation_values.min()) if len(validation_values) else None,
            "encoder_sha256_before_projection": before,
            "encoder_sha256_after_projection": after,
            "cache_directory": str(cache),
            "cache_fingerprint": fingerprint,
            "cache_reused": False,
            "versions": versions,
            "elapsed_seconds": float(time.time() - started),
            "checkpoint": "final training weights after early stopping",
        }
        # Lightning may flush its event logs after training returns; hash only
        # durable scientific artifacts, not mutable runtime logging files.
        artifacts = {
            str(path.relative_to(cache)): _hash_file(path)
            for path in cache.rglob("*")
            if path.is_file()
            and path != manifest_path
            and path.suffix != ".tmp"
            and "logs" not in path.relative_to(cache).parts
        }
        _json(
            manifest_path,
            {
                "fingerprint": fingerprint,
                "identity": identity,
                "completed": True,
                "artifact_sha256": artifacts,
                "provenance": info,
            },
        )
        print(
            f"[scVI] Encoded {len(Z):,} rows with frozen weights after {epochs_run} epochs "
            f"in {(time.time() - started) / 60:.1f} min",
            flush=True,
        )
        return Z, info
    finally:
        torch.set_num_threads(previous_threads)
        del model, training, full
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
