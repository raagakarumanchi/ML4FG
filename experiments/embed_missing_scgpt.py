"""Embed newly sampled cells with the baseline notebook's frozen scGPT encoder.

This helper neither installs scGPT nor downloads or modifies checkpoint files.
Use scGPT commit cebd6fae, the same args/vocab/weights, and raw Census counts.
It intentionally adds no normalisation to the upstream embedding output.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _hash_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _hash_csr(matrix):
    result = hashlib.sha256(str(matrix.shape).encode())
    for array in (matrix.indptr, matrix.indices, matrix.data):
        result.update(str(array.dtype).encode())
        buffer = memoryview(np.ascontiguousarray(array)).cast("B")
        for start in range(0, len(buffer), 4 * 1024 * 1024):
            result.update(buffer[start : start + 4 * 1024 * 1024])
    return result.hexdigest()


def _fast_vocab_patch():
    """Avoid reindexing the vocabulary when appending a new token."""
    from scgpt.tokenizer import vocab_compat as vc

    original = vc.BuiltinVocab.insert_token
    if getattr(original, "_ml4fg_fast_insert", False):
        return

    def fast_insert(self, token, index):
        if index == len(self._itos) and token not in self._stoi:
            self._itos.append(token)
            self._stoi[token] = index
            return
        return original(self, token, index)

    fast_insert._ml4fg_fast_insert = True
    vc.BuiltinVocab.insert_token = fast_insert


def _vocab_and_args(model_dir):
    from scgpt.tokenizer import GeneVocab

    _fast_vocab_patch()
    vocab = GeneVocab.from_file(model_dir / "vocab.json")
    for token in ["<pad>", "<cls>", "<eoc>"]:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab["<pad>"])
    cfg = json.loads((model_dir / "args.json").read_text())
    return vocab, cfg


def _load_model(model_dir, vocab, cfg, device):
    """Load the human checkpoint with the frozen atlas model settings."""
    import torch
    from scgpt.model import TransformerModel
    from scgpt.utils import load_pretrained

    model = TransformerModel(
        ntoken=len(vocab),
        d_model=cfg["embsize"],
        nhead=cfg["nheads"],
        d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"],
        nlayers_cls=cfg["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=cfg["dropout"],
        pad_token=cfg["pad_token"],
        pad_value=cfg["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=False,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    load_pretrained(model, torch.load(model_dir / "best_model.pt", map_location="cpu"), verbose=False)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def embed_new_cells(
    adata,
    model_dir,
    out_dir,
    *,
    batch_size=64,
    chunk=2000,
    max_seq_len=1200,
    seed=0,
    row_id_column="soma_joinid",
    device=None,
):
    """Return row-aligned embeddings; write a content-verified separate cache.

    The numeric observation column ``row_id_column`` must identify each cell
    exactly once. With the default, this is the Census soma_joinid. Gene
    symbols come from ``var.feature_name`` when present, otherwise ``var_names``.
    Content identity covers ordered cells, raw model-input counts, ordered gene
    tokens, actual checkpoint hashes/args, and the embedding settings. A cached
    array is accepted only with its exact row manifest and finite expected shape.
    """
    import anndata as ad
    import torch
    from scgpt.tasks.cell_emb import get_batch_cell_embeddings

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    if adata.n_obs < 1 or adata.n_vars < 1:
        raise ValueError("No extra cells or genes to embed")
    if row_id_column not in adata.obs:
        raise ValueError(f"New-cell metadata needs {row_id_column} for row alignment")
    if batch_size < 1 or chunk < 1 or max_seq_len < 2:
        raise ValueError("Invalid embedding batch, chunk or sequence length")
    identifiers = [row_id_column, "dataset_id", "donor_id", "observation_joinid"]
    if row_id_column != "soma_joinid":
        identifiers.append("cell_id")
    row_columns = [name for name in dict.fromkeys(identifiers) if name in adata.obs]
    rows = adata.obs[row_columns].copy().reset_index(drop=True)
    if rows[row_id_column].isna().any() or rows[row_id_column].duplicated().any():
        raise ValueError(f"Missing or duplicate {row_id_column}")
    numeric_ids = pd.to_numeric(rows[row_id_column], errors="raise").to_numpy()
    if not np.isfinite(numeric_ids).all() or not np.equal(numeric_ids, np.floor(numeric_ids)).all():
        raise ValueError(f"{row_id_column} must contain finite integers")
    rows[row_id_column] = numeric_ids.astype(np.int64)
    if rows[row_id_column].duplicated().any():
        raise ValueError(f"Duplicate numeric {row_id_column}")
    genes = (
        adata.var.feature_name.astype(str).to_numpy()
        if "feature_name" in adata.var
        else adata.var_names.astype(str).to_numpy()
    )
    if len(set(genes)) != len(genes):
        raise ValueError("Gene symbols must be unique, as in the baseline gene space")
    X = sp.csr_matrix(adata.X, dtype=np.float32, copy=True)
    for start in range(0, X.nnz, 5_000_000):
        data = X.data[start : start + 5_000_000]
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("Raw counts contain negative or non-finite values")
        if not np.allclose(data, np.rint(data), atol=1e-4):
            raise ValueError("Pass raw counts, not normalised expression")
    vocab, cfg = _vocab_and_args(model_dir)
    vocab_genes = set(vocab.get_stoi().keys())
    keep = np.array([gene in vocab_genes for gene in genes])
    if not keep.any():
        raise ValueError("No input gene symbols match the baseline vocabulary")
    X = X[:, keep].tocsr()
    X.sum_duplicates()
    X.sort_indices()
    if (np.asarray(X.sum(axis=1)).ravel() <= 0).any():
        raise ValueError("An extra cell has no expressed scGPT-vocabulary genes")
    gene_ids = np.array([vocab[gene] for gene in genes[keep]], dtype=int)
    gene_manifest = pd.DataFrame(
        {"input_column": np.flatnonzero(keep), "feature_name": genes[keep], "token_id": gene_ids}
    )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    row_text = rows.to_csv(index=False)
    gene_text = gene_manifest.to_csv(index=False)
    identity = {
        "schema_version": 1,
        "baseline_notebook": "01_scgpt_frozen_baseline.ipynb cells 5/8/20",
        "scgpt_git_ref_expected": "cebd6fae",
        "seed": seed,
        "batch_size": batch_size,
        "versions": {
            name: importlib.metadata.version(name) for name in ["scgpt", "torch", "numpy", "anndata"]
        },
        "scgpt_install_source": importlib.metadata.distribution("scgpt").read_text("direct_url.json"),
        "chunk": chunk,
        "max_seq_len": max_seq_len,
        "cell_embedding_mode": "cls",
        "device": device,
        "extra_normalisation": "none; unmodified upstream embedding output",
        "rows_sha256": hashlib.sha256(row_text.encode()).hexdigest(),
        "gene_tokens_sha256": hashlib.sha256(gene_text.encode()).hexdigest(),
        "raw_model_input_sha256": _hash_csr(X),
        "model_input_shape": list(X.shape),
        "model_files_sha256": {
            name: _hash_file(model_dir / name) for name in ["best_model.pt", "args.json", "vocab.json"]
        },
        "model_args": cfg,
        "architecture_overrides": {
            "do_mvc": True,
            "do_dab": False,
            "use_batch_labels": False,
            "domain_spec_batchnorm": False,
            "explicit_zero_prob": False,
            "use_fast_transformer": False,
            "fast_transformer_backend": "flash",
            "pre_norm": False,
            "n_cls": 1,
        },
    }
    identity_text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    cache_key = hashlib.sha256(identity_text.encode()).hexdigest()
    cache_dir = out_dir / f"extra_scgpt_{cache_key[:16]}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = cache_dir / "scgpt_extra_embeddings.npy"
    rows_path = cache_dir / "scgpt_extra_embeddings_rows.csv"
    genes_path = cache_dir / "scgpt_extra_gene_tokens.csv"
    manifest_path = cache_dir / "manifest.json"
    expected_shape = (len(rows), int(cfg["embsize"]))
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("identity") != identity:
            raise ValueError("Embedding content cache identity mismatch")
        if rows_path.read_text() != row_text or genes_path.read_text() != gene_text:
            raise ValueError("Embedding cache cell or gene manifest mismatch")
        E = np.load(embedding_path)
        if E.shape != expected_shape or not np.isfinite(E).all():
            raise ValueError("Cached extra-cell embeddings are invalid")
        if manifest.get("embeddings_sha256") != _hash_file(embedding_path):
            raise ValueError("Cached extra-cell embedding checksum changed")
        print(f"Reusing verified extra scGPT cache: {cache_dir}", flush=True)
        return E
    print(
        f"Embedding {len(rows):,} extra cells; {keep.sum():,}/{len(keep):,} vocabulary genes; "
        f"device={device}, batch={batch_size}, chunk={chunk}",
        flush=True,
    )
    model = _load_model(model_dir, vocab, cfg, device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    shim = not hasattr(os, "sched_getaffinity")
    if shim:
        os.sched_getaffinity = lambda pid: set()
    started, outputs = time.time(), []
    try:
        for start in range(0, X.shape[0], chunk):
            sub = ad.AnnData(X=X[start : start + chunk])
            outputs.append(
                get_batch_cell_embeddings(
                    sub,
                    cell_embedding_mode="cls",
                    model=model,
                    vocab=vocab,
                    max_length=max_seq_len,
                    batch_size=batch_size,
                    model_configs=cfg,
                    gene_ids=gene_ids,
                )
            )
            print(f"  Embedded {min(start + chunk, X.shape[0]):,}/{X.shape[0]:,} extra cells", flush=True)
    finally:
        if shim:
            del os.sched_getaffinity
    E = np.concatenate(outputs).astype(np.float32)
    if E.shape != expected_shape or not np.isfinite(E).all():
        raise ValueError(f"Invalid extra-cell embedding shape or values: {E.shape}")
    temporary = embedding_path.with_suffix(".npy.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, E)
    temporary.replace(embedding_path)
    rows_path.write_text(row_text)
    genes_path.write_text(gene_text)
    manifest = {
        "identity": identity,
        "cache_key": cache_key,
        "embeddings_sha256": _hash_file(embedding_path),
        "shape": list(E.shape),
        "elapsed_seconds": time.time() - started,
        "mean_embedding_norm": float(np.linalg.norm(E, axis=1).mean()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved separate extra-cell embeddings: {cache_dir}", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return E
