"""Safely align the preserved scGPT baseline with AIDA's finer author labels.

The baseline directory is read-only. New metadata caches and sampling plans are
written exclusively beneath ``out_dir``. Expression for sampled B cells missing
from the baseline is deliberately not downloaded or embedded by this module.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    from .aida_author_metadata import (
        AIDA_AUTHOR_URL,
        AIDA_DATASET_ID,
        CENSUS_VERSION,
        attach_author_labels,
        read_author_obs,
    )
except ImportError:
    from aida_author_metadata import (
        AIDA_AUTHOR_URL,
        AIDA_DATASET_ID,
        CENSUS_VERSION,
        attach_author_labels,
        read_author_obs,
    )


BASELINE_DIR = "/content/drive/MyDrive/ML4FG/scgpt_baseline/full"
OUTPUT_DIR = "/content/drive/MyDrive/ML4FG/scgpt_fine_labels/2026-11-13"
ELIGIBLE_POPULATIONS = (
    "Singaporean Chinese",
    "Singaporean Malay",
    "Singaporean Indian",
    "Japanese",
    "Korean",
    "Thai",
)
B_CLASSES = ("naive_B", "memory_B_IGHMhi", "memory_B_IGHMlo", "atypical_B")
BRIDGE_COLUMNS = (
    "soma_joinid",
    "observation_joinid",
    "dataset_id",
    "donor_id",
    "cell_type",
)


def _output_directory(baseline_dir, out_dir):
    base = Path(baseline_dir).expanduser().resolve()
    output = Path(out_dir).expanduser().resolve()
    if base == output or base in output.parents or output in base.parents:
        raise ValueError("Baseline and experiment outputs must be separate directory trees")
    if not base.is_dir():
        raise FileNotFoundError(f"Preserved baseline directory does not exist: {base}")
    cache = output / "data"
    cache.mkdir(parents=True, exist_ok=True)
    return base, output, cache


def _save_parquet(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary)
    temporary.replace(path)


def _baseline_manifest(base):
    """Inventory every preserved file; hash small text result/metadata files."""
    manifest = {}
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        details = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if stat.st_size <= 5_000_000 and path.suffix.lower() in {
            ".csv",
            ".tsv",
            ".json",
            ".md",
            ".txt",
            ".yaml",
            ".yml",
        }:
            details["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[str(path.relative_to(base))] = details
    return manifest


def _read_bridge(cache, *, census=None, census_bridge=None):
    path = cache / f"aida_census_bridge_{CENSUS_VERSION}.parquet"
    if census_bridge is not None:
        bridge = census_bridge.copy()
    elif path.exists():
        bridge = pd.read_parquet(path)
    else:
        import cellxgene_census

        context = (
            nullcontext(census)
            if census is not None
            else cellxgene_census.open_soma(census_version=CENSUS_VERSION)
        )
        with context as opened:
            bridge = cellxgene_census.get_obs(
                opened,
                "homo_sapiens",
                value_filter=f"dataset_id == '{AIDA_DATASET_ID}'",
                column_names=list(BRIDGE_COLUMNS),
            )
    missing = set(BRIDGE_COLUMNS) - set(bridge)
    if missing:
        raise ValueError(f"AIDA Census bridge lacks {sorted(missing)}")
    bridge = bridge[list(BRIDGE_COLUMNS)].copy()
    if bridge.empty or bridge.isna().any().any():
        raise ValueError("AIDA Census bridge is empty or contains missing values")
    if not bridge.dataset_id.astype(str).eq(AIDA_DATASET_ID).all():
        raise ValueError("Bridge contains a dataset other than AIDA")
    for key in ("soma_joinid", "observation_joinid"):
        if not bridge[key].is_unique:
            raise ValueError(f"Duplicate {key} in AIDA bridge")
    # Cache only validated data, and only outside the preserved baseline.
    if not path.exists():
        _save_parquet(bridge, path)
    return bridge


def _read_authors(cache, author_obs=None):
    path = cache / "aida_author_obs_f89a12c2.parquet"
    if author_obs is None:
        author_obs = pd.read_parquet(path) if path.exists() else read_author_obs()
    required = {
        "observation_joinid",
        "author_cell_type",
        "Annotation_Level4",
        "donor_id",
        "self_reported_ethnicity",
    }
    if required - set(author_obs):
        raise ValueError(f"Author metadata lacks {sorted(required - set(author_obs))}")
    if author_obs.observation_joinid.isna().any() or not author_obs.observation_joinid.is_unique:
        raise ValueError("Author observation_joinid must be unique and non-missing")
    if not author_obs.index.is_unique:
        raise ValueError("Author source observation names must be unique")
    if not path.exists():
        _save_parquet(author_obs, path)
    return author_obs


def plan_b_cells(author_obs, census_bridge, fine_obs, *, maximum_per_donor=100, seed=20261113):
    """Uniform per-donor sample within all four B classes, including atypical B.

    This replaces the B population of the old sample rather than appending every
    atypical B cell to it. Its label frequencies are a random sample of eligible
    B4 cells per donor. Donor assignments are inherited unchanged from baseline.
    ``cached_input_row`` identifies reusable aligned cells; -1 needs fresh counts
    and scGPT embedding. The plan includes matched cached cells as well as extras.
    """
    if maximum_per_donor < 1:
        raise ValueError("maximum_per_donor must be positive")
    donor_rows = fine_obs[["donor_id", "population", "split"]].drop_duplicates()
    if donor_rows.donor_id.duplicated().any():
        raise ValueError("A preserved donor has multiple populations or split assignments")
    donor_rows = donor_rows[donor_rows.population.isin(ELIGIBLE_POPULATIONS)]
    eligible = author_obs[
        author_obs.author_cell_type.astype(str).isin(B_CLASSES)
        & author_obs.self_reported_ethnicity.astype(str).isin(ELIGIBLE_POPULATIONS)
        & author_obs.donor_id.astype(str).isin(donor_rows.donor_id.astype(str))
    ].copy()
    eligible["source_obs_name"] = eligible.index.astype(str)
    eligible["donor_id"] = eligible.donor_id.astype(str)
    eligible = eligible.merge(donor_rows, on="donor_id", validate="many_to_one")
    if not eligible.self_reported_ethnicity.astype(str).eq(eligible.population.astype(str)).all():
        raise ValueError("B-cell author population disagrees with preserved donor population")
    # Stable sorting makes random sampling independent of HDF5/merge order.
    eligible = eligible.sort_values(["donor_id", "observation_joinid"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    selected = []
    for _, group in eligible.groupby("donor_id", sort=True):
        indices = rng.choice(group.index.to_numpy(), min(maximum_per_donor, len(group)), replace=False)
        selected.extend(indices.tolist())
    plan = eligible.loc[sorted(selected)].copy()
    # Every selected source cell must be present in the pinned Census. Do not
    # silently discard version-incompatible rows and change class prevalence.
    bridge = census_bridge[["soma_joinid", "observation_joinid", "donor_id"]].rename(
        columns={"donor_id": "census_donor_id"}
    )
    plan = plan.merge(bridge, on="observation_joinid", how="left", validate="one_to_one", indicator=True)
    if not plan["_merge"].eq("both").all():
        raise ValueError("Some sampled B cells are missing from pinned Census; check source version")
    plan = plan.drop(columns="_merge")
    if not plan.donor_id.astype(str).eq(plan.census_donor_id.astype(str)).all():
        raise ValueError("Sampled B-cell source and Census donor identifiers disagree")
    plan["soma_joinid"] = plan.soma_joinid.astype(np.int64)
    reuse = pd.Series(np.arange(len(fine_obs)), index=fine_obs.soma_joinid.to_numpy())
    plan["cached_input_row"] = plan.soma_joinid.map(reuse).fillna(-1).astype(np.int64)
    plan["dataset"] = "AIDA"
    plan = plan.sort_values("soma_joinid").reset_index(drop=True)
    plan["plan_row"] = np.arange(len(plan), dtype=np.int64)
    if not plan.soma_joinid.is_unique:
        raise ValueError("Duplicate selected B-cell Census identifiers")
    return plan


def prepare_cached_fine_data(
    baseline_dir=BASELINE_DIR,
    out_dir=OUTPUT_DIR,
    *,
    census=None,
    census_bridge=None,
    author_obs=None,
    maximum_b_per_donor=100,
    b_seed=20261113,
):
    """Return fine_obs/E_fine/X_fine/var_fine and a separately sampled B4 plan.

    All returned main arrays share exactly fine_obs order. The B plan is a
    separate cohort: evaluate B4 using the entire plan after filling missing
    counts/embeddings, not by adding its extras to the original B sample.
    """
    import anndata as ad

    base, output, cache = _output_directory(baseline_dir, out_dir)
    paths = {
        "splits": base / "data/splits.csv",
        "embedding_rows": base / "embeddings/scgpt_cls_embeddings_rows.csv",
        "embeddings": base / "embeddings/scgpt_cls_embeddings.npy",
        "counts": base / "data/counts_subset.h5ad",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required read-only baseline artifact is missing: {path}")
    original_stats = _baseline_manifest(base)
    cells = pd.read_csv(paths["splits"])
    manifest = pd.read_csv(paths["embedding_rows"])
    required = {"dataset", "soma_joinid", "donor_id", "population", "split"}
    if required - set(cells):
        raise ValueError(f"Preserved splits lack {sorted(required - set(cells))}")
    if len(cells) != len(manifest) or not np.array_equal(
        cells.soma_joinid.to_numpy(), manifest.soma_joinid.to_numpy()
    ):
        raise ValueError("Embedding row manifest does not exactly match preserved splits order")
    if not cells.soma_joinid.is_unique or cells["soma_joinid"].isna().any():
        raise ValueError("Preserved cell identifiers must be unique and non-missing")
    donor_check = cells.groupby("donor_id")[["population", "split"]].nunique()
    if not donor_check.eq(1).all().all():
        raise ValueError("Preserved donor appears in multiple populations or splits")
    E_all = np.load(paths["embeddings"], mmap_mode="r")
    if E_all.ndim != 2 or E_all.shape[0] != len(cells):
        raise ValueError("Embedding dimensions do not match preserved splits")
    aida_positions = np.flatnonzero(cells.dataset.eq("AIDA").to_numpy())
    if not len(aida_positions):
        raise ValueError("No AIDA cells are present in the baseline")
    aida = cells.iloc[aida_positions].copy().reset_index(drop=True)
    aida["baseline_embedding_row"] = aida_positions
    bridge = _read_bridge(cache, census=census, census_bridge=census_bridge)
    authors = _read_authors(cache, author_obs)
    fine_obs = attach_author_labels(aida, census_bridge=bridge, author_obs=authors)
    if not np.array_equal(fine_obs.soma_joinid.to_numpy(), aida.soma_joinid.to_numpy()):
        raise AssertionError("Author-label attachment changed the preserved AIDA row order")
    E_fine = np.asarray(E_all[aida_positions], dtype=np.float32)
    if not np.isfinite(E_fine).all():
        raise ValueError("Non-finite cached scGPT embeddings")
    counts = ad.read_h5ad(paths["counts"], backed="r")
    try:
        if "soma_joinid" not in counts.obs or "donor_id" not in counts.obs:
            raise ValueError("Raw-count cache lacks cell IDs and donor IDs for independent alignment")
        count_ids = counts.obs.soma_joinid.to_numpy()
        if len(count_ids) != len(cells) or len(np.unique(count_ids)) != len(count_ids):
            raise ValueError("Raw-count cache does not contain one unique row per preserved cell")
        positions = pd.Series(np.arange(len(count_ids)), index=count_ids).reindex(aida.soma_joinid)
        if positions.isna().any():
            raise ValueError("Preserved AIDA cells are missing from raw-count cache")
        positions = positions.to_numpy(dtype=np.int64)
        if not np.array_equal(
            counts.obs.iloc[positions].donor_id.astype(str).to_numpy(),
            aida.donor_id.astype(str).to_numpy(),
        ):
            raise ValueError("Cached counts and preserved splits disagree on donor identity")
        sort_order = np.argsort(positions)
        # Sorted disk reads work with backed sparse HDF5 storage; undo the sort
        # explicitly rather than relying on backend fancy-index row behaviour.
        X_disk_order = sp.csr_matrix(counts.X[positions[sort_order], :], dtype=np.float32)
        X_fine = X_disk_order[np.argsort(sort_order)].tocsr()
        var_fine = counts.var.copy()
    finally:
        counts.file.close()
    if X_fine.shape[0] != len(fine_obs) or E_fine.shape[0] != len(fine_obs):
        raise AssertionError("Independent count and embedding alignment has inconsistent dimensions")
    b_plan = plan_b_cells(authors, bridge, fine_obs, maximum_per_donor=maximum_b_per_donor, seed=b_seed)
    extra_B_candidates = b_plan.loc[b_plan.cached_input_row.lt(0)].copy()
    _save_parquet(fine_obs, cache / "fine_obs_cached.parquet")
    _save_parquet(b_plan, cache / "b4_sample_plan.parquet")
    _save_parquet(extra_B_candidates, cache / "b4_missing_cells.parquet")
    missing_support = b_plan.groupby(["population", "split", "author_cell_type"], observed=True).agg(
        cells=("donor_id", "size"), donors=("donor_id", "nunique")
    )
    missing_support.to_csv(cache / "b4_sample_support.csv")
    final_stats = _baseline_manifest(base)
    if original_stats != final_stats:
        raise RuntimeError("A preserved baseline artifact changed during the read-only preparation")
    provenance = {
        "baseline_directory_read_only": str(base),
        "experiment_directory": str(output),
        "baseline_file_manifest": original_stats,
        "census_version": CENSUS_VERSION,
        "author_metadata_url": AIDA_AUTHOR_URL,
        "baseline_rows": len(cells),
        "cached_aida_rows": len(fine_obs),
        "embedding_dimensions": list(E_fine.shape),
        "raw_count_dimensions": list(X_fine.shape),
        "ordered_aida_soma_joinid_sha256": hashlib.sha256(
            fine_obs.soma_joinid.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
        "alignment": "splits == embedding manifest; counts keyed by soma_joinid+donor; author labels via pinned Census observation_joinid+donor",
        "b_sampling": {
            "classes": B_CLASSES,
            "maximum_per_donor": maximum_b_per_donor,
            "seed": b_seed,
            "sampled_cells": len(b_plan),
            "reused_cached_cells": int(b_plan.cached_input_row.ge(0).sum()),
            "missing_cells": len(extra_B_candidates),
            "cohort_rule": "replace old B cohort with full B4 sample plan; do not append all atypical cells",
        },
    }
    (cache / "preparation_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"Verified {len(fine_obs):,} cached AIDA cells; original baseline unchanged. "
        f"B4 sample: {len(b_plan):,} cells, {len(extra_B_candidates):,} new embeddings needed.",
        flush=True,
    )
    return {
        "fine_obs": fine_obs,
        "E_fine": E_fine,
        "X_fine": X_fine,
        "var_fine": var_fine,
        "b4_sample_plan": b_plan,
        "extra_B_candidates": extra_B_candidates,
        "author_obs": authors,
        "b4_plan": b_plan,
        "b4_missing": extra_B_candidates,
        "census_bridge": bridge,
        "provenance": provenance,
    }
