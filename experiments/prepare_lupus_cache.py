"""Small Perez lupus cohort acquisition; original baseline files are untouched.

Read source observation annotations through bounded HTTP ranges, then retrieve
only selected raw-count cells from Census. Dependencies: numpy, pandas, scipy,
pyarrow, h5py, anndata, cellxgene-census. No model loading/training occurs here.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATASET_ID = "218acb0f-9f2f-4f76-b90b-15a4b7c7f629"
DATASET_VERSION_ID = "c55dc602-d168-4d15-acc1-5de4f2f5d551"
SOURCE_URL = f"https://datasets.cellxgene.cziscience.com/{DATASET_VERSION_ID}.h5ad"
CENSUS_VERSION = "2025-11-08"
DEFAULT_OUTPUT = "/content/drive/MyDrive/ML4FG/scgpt_lupus/2026-11-13"
EXPECTED = {"European American": {"SLE": 26, "normal": 22}, "Asian": {"SLE": 26, "normal": 22}}
FIELDS = [
    "donor_id",
    "self_reported_ethnicity",
    "disease",
    "Processing_Cohort",
    "author_cell_type",
    "disease_state",
    "sex",
    "development_stage",
]


class BoundedHTTPRangeReader(io.RawIOBase):
    """Refuse full-file responses and cap actual received payload bytes."""

    def __init__(self, url, limit=256 * 1024**2, block_size=64 * 1024):
        self.url, self.pos, self.fetched, self.requests = str(url), 0, 0, 0
        self.limit, self.block = int(limit), int(block_size)
        self.cache = collections.OrderedDict()
        with self._response(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
            if len(r.read(2)) != 1:
                raise ValueError("Invalid initial byte range")
        self.fetched = 1

    def _response(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        r = urllib.request.urlopen(req, timeout=30)
        self.requests += 1
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
            r.close()
            raise ValueError("HTTP range ignored; refusing full-atlas download")
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = int(offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset)
        if self.pos < 0:
            raise ValueError("Negative seek")
        return self.pos

    def readinto(self, b):
        n, done, dest = max(0, min(len(b), self.size - self.pos)), 0, memoryview(b)
        while done < n:
            key = self.pos // self.block
            start = key * self.block
            if key not in self.cache:
                end = min(start + self.block, self.size) - 1
                length = end - start + 1
                if self.fetched + length > self.limit:
                    raise RuntimeError("Source metadata byte cap exceeded; full download is forbidden")
                with self._response(start, end) as r:
                    chunk = r.read(length + 1)
                if len(chunk) != length:
                    raise ValueError("Invalid HTTP range length")
                self.fetched += length
                self.cache[key] = chunk
                if len(self.cache) > 512:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            chunk = self.cache[key]
            offset = self.pos - start
            length = min(n - done, len(chunk) - offset)
            dest[done : done + length] = chunk[offset : offset + length]
            self.pos += length
            done += length
        return n


def _column(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
    if "categories" in node and "codes" in node:
        return pd.Categorical.from_codes(node["codes"][:], _column(node["categories"]))
    raise ValueError(f"Unsupported source annotation: {node.name}")


def _coverage(obs, expected=EXPECTED):
    donors = obs[["donor_id", "population", "disease"]].drop_duplicates()
    if donors.donor_id.duplicated().any():
        raise ValueError("Donor ancestry/diagnosis conflicts")
    counts = {
        str(p): {str(d): len(g) for d, g in part.groupby("disease", observed=True)}
        for p, part in donors.groupby("population", observed=True)
    }
    if expected is not None and counts != expected:
        raise ValueError(f"Expected 96 cohort-4 donors with 26 SLE/22 normal per ancestry; found {counts}")
    return counts


def select_lupus_source_cells(
    maximum_per_donor=200,
    seed=20261113,
    *,
    source_url=SOURCE_URL,
    expected_counts=EXPECTED,
    maximum_metadata_bytes=256 * 1024**2,
):
    """Sample exact cohort-4 cM rows; source positions never become Census IDs."""
    if maximum_per_donor < 1:
        raise ValueError("Cell cap must be positive")
    remote = (
        BoundedHTTPRangeReader(source_url, limit=maximum_metadata_bytes)
        if str(source_url).startswith("http")
        else None
    )
    with h5py.File(remote if remote is not None else source_url, "r") as handle:
        source = handle["obs"]
        if set(FIELDS + ["observation_joinid"]) - set(source):
            raise ValueError("Source lacks required clinical/cell IDs")
        print("Reading source observation annotations only...", flush=True)
        obs = pd.DataFrame({key: _column(source[key]) for key in FIELDS})
        obs["source_obs_row"] = np.arange(len(obs))
        obs["source_disease"] = obs.disease.astype(str)
        obs["disease"] = obs.source_disease.map({"systemic lupus erythematosus": "SLE", "normal": "normal"})
        obs["population"] = obs.self_reported_ethnicity.astype(str)
        cohort = obs[obs.Processing_Cohort.astype(str).eq("4.0") & obs.population.isin(EXPECTED)].copy()
        _coverage(cohort, expected_counts)
        mono = cohort[cohort.author_cell_type.astype(str).eq("cM")].copy()
        _coverage(mono, expected_counts)
        available = mono.groupby("donor_id", observed=True).size()
        choices, rng = [], np.random.default_rng(seed)
        for _, group in mono.groupby("donor_id", sort=True, observed=True):
            choices.extend(
                rng.choice(group.index.to_numpy(), min(maximum_per_donor, len(group)), replace=False)
            )
        selected = mono.loc[sorted(choices)].copy()
        selected["available_classical_monocytes"] = selected.donor_id.map(available).astype(int)
        # Read ID arrays in contiguous blocks instead of thousands of HDF5
        # fancy-index selections. Only the observation ID field is accessed.
        positions = selected.source_obs_row.to_numpy()
        blocks = positions // 8192
        ids = np.empty(len(selected), dtype=object)
        for block in np.unique(blocks):
            keep = np.flatnonzero(blocks == block)
            start = int(block * 8192)
            values = source["observation_joinid"].asstr()[start : min(start + 8192, len(obs))]
            ids[keep] = values[positions[keep] - start]
        selected["observation_joinid"] = ids
    if remote is not None:
        remote.close()
    if selected.observation_joinid.isna().any() or not selected.observation_joinid.is_unique:
        raise ValueError("Missing/duplicate source cell IDs")
    selected = selected.reset_index(drop=True)
    manifest = {
        "source_url": str(source_url),
        "source_version": DATASET_VERSION_ID,
        "http_status": 206 if remote is not None else "local test fixture",
        "http_bytes": remote.fetched if remote is not None else None,
        "http_byte_cap": maximum_metadata_bytes,
        "expression_read_from_atlas": False,
        "donor_coverage": _coverage(selected, expected_counts),
        "selected_cells": len(selected),
        "available_monocytes_minimum": int(available.min()),
        "sampling_seed": seed,
        "maximum_per_donor": maximum_per_donor,
    }
    return selected, manifest


def _json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temp.replace(path)


def _raw(adata, obs):
    if adata.n_obs != len(obs) or not adata.obs.soma_joinid.is_unique:
        raise ValueError("Raw count rows differ from selected cohort")
    ix = pd.Index(adata.obs.soma_joinid).get_indexer(obs.soma_joinid)
    if (ix < 0).any():
        raise ValueError("Missing selected raw-count cells")
    adata = adata[ix].copy()
    if not np.array_equal(adata.obs.donor_id.astype(str).to_numpy(), obs.donor_id.astype(str).to_numpy()):
        raise ValueError("Raw donor mismatch")
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    for start in range(0, adata.X.nnz, 5_000_000):
        x = adata.X.data[start : start + 5_000_000]
        if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x, np.rint(x), atol=1e-4):
            raise ValueError("Expected finite nonnegative raw integer counts")
    if (np.asarray(adata.X.sum(1)).ravel() <= 0).any():
        raise ValueError("Zero-count selected cell")
    if not adata.var.feature_name.astype(str).is_unique:
        raise ValueError("Duplicate gene symbols")
    adata.obs = obs.set_index(obs.soma_joinid.astype(str)).copy()
    adata.obs.index.name = "cell_id"
    adata.obs["raw_library_size"] = np.asarray(adata.X.sum(1)).ravel()
    adata.var_names = adata.var.feature_name.astype(str).to_numpy()
    return adata


def prepare_lupus_cache(
    out_dir=DEFAULT_OUTPUT,
    *,
    maximum_per_donor=200,
    seed=20261113,
    vocab_path=None,
    census=None,
    census_version=CENSUS_VERSION,
    source_url=SOURCE_URL,
    expected_counts=EXPECTED,
    maximum_metadata_bytes=256 * 1024**2,
):
    """Return dict adata/obs/coverage/provenance/output_directory for Colab.

    adata.X contains raw counts; obs includes donor_id, disease=SLE/normal,
    population=European American/Asian, Processing_Cohort, source labels,
    sex, age stage, available/sampled cell counts and stable cell IDs. Cached
    settings cannot change silently: choose a new directory for another run.
    """
    import anndata as ad
    import cellxgene_census

    started = time.time()
    output = Path(out_dir).expanduser().resolve()
    if any(p in {"scgpt_baseline", "scgpt_fine_labels"} for p in output.parts):
        raise ValueError("Lupus outputs must remain separate from original scGPT results")
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    vb = Path(vocab_path).read_bytes() if vocab_path is not None else None
    config = {
        "dataset_id": DATASET_ID,
        "source_url": str(source_url),
        "census_version": census_version,
        "cohort": "4.0",
        "author_cell_type": "cM",
        "cell_cap": maximum_per_donor,
        "seed": seed,
        "expected_counts": expected_counts,
        "vocab_sha256": hashlib.sha256(vb).hexdigest() if vb else None,
    }
    config_path = data / "preparation_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Cached preparation settings differ; use a new lupus output directory")
    if not config_path.exists():
        _json(config_path, config)
    source_path, source_manifest = (
        data / "source_selected_obs.parquet",
        data / "source_metadata_provenance.json",
    )
    if source_path.exists():
        if not source_manifest.exists():
            raise ValueError("Source cache lacks its provenance")
        selected = pd.read_parquet(source_path)
        provenance = json.loads(source_manifest.read_text())
        _coverage(selected, expected_counts)
    else:
        selected, provenance = select_lupus_source_cells(
            maximum_per_donor,
            seed,
            source_url=source_url,
            expected_counts=expected_counts,
            maximum_metadata_bytes=maximum_metadata_bytes,
        )
        selected.to_parquet(source_path)
        _json(source_manifest, provenance)
    raw_path, meta_path = data / "raw_counts.h5ad", data / "selected_obs.parquet"
    if raw_path.exists() and meta_path.exists():
        metadata = pd.read_parquet(meta_path)
        adata = _raw(ad.read_h5ad(raw_path), metadata)
    else:
        context = (
            nullcontext(census)
            if census is not None
            else cellxgene_census.open_soma(census_version=census_version)
        )
        with context as opened:
            inventory = (
                opened["census_info"]["datasets"]
                .read(value_filter=f"dataset_id == '{DATASET_ID}'")
                .concat()
                .to_pandas()
            )
            if len(inventory) != 1:
                raise ValueError(f"Lupus dataset absent/ambiguous in pinned Census {census_version}")
            print(
                f"Dataset verified in Census {census_version}; matching exact cohort-4 cells...", flush=True
            )
            bridge_path = data / "census_obs_bridge.parquet"
            if bridge_path.exists():
                bridge = pd.read_parquet(bridge_path)
            else:
                bridge = cellxgene_census.get_obs(
                    opened,
                    "homo_sapiens",
                    value_filter=f"dataset_id == '{DATASET_ID}'",
                    column_names=[
                        "soma_joinid",
                        "observation_joinid",
                        "dataset_id",
                        "donor_id",
                        "self_reported_ethnicity",
                        "disease",
                        "cell_type",
                        "assay",
                    ],
                )
                bridge.to_parquet(bridge_path)
            if not bridge.observation_joinid.is_unique or not bridge.soma_joinid.is_unique:
                raise ValueError("Duplicate Census cell IDs")
            matched = bridge.set_index("observation_joinid").reindex(selected.observation_joinid.to_numpy())
            if matched.soma_joinid.isna().any() or not matched.dataset_id.astype(str).eq(DATASET_ID).all():
                raise ValueError("Source IDs do not match pinned Census; check dataset versions")
            for a, b in [
                ("donor_id", "donor_id"),
                ("self_reported_ethnicity", "self_reported_ethnicity"),
                ("source_disease", "disease"),
            ]:
                if not np.array_equal(selected[a].astype(str).to_numpy(), matched[b].astype(str).to_numpy()):
                    raise ValueError(f"Source/Census {a} mismatch")
            if not matched.cell_type.astype(str).isin(["classical monocyte", "CD14-positive monocyte"]).all():
                raise ValueError("Author cM does not map to classical/CD14 monocytes")
            if not matched.assay.astype(str).eq("10x 3' v2").all():
                raise ValueError("Unexpected assay in matched cohort")
            metadata = selected.copy()
            metadata["soma_joinid"] = matched.soma_joinid.to_numpy(dtype=np.int64)
            metadata["dataset_id"] = DATASET_ID
            metadata["census_cell_type"] = matched.cell_type.astype(str).to_numpy()
            metadata["assay"] = matched.assay.astype(str).to_numpy()
            metadata = metadata.sort_values("soma_joinid").reset_index(drop=True)
            _coverage(metadata, expected_counts)
            var = cellxgene_census.get_var(
                opened, "homo_sapiens", column_names=["soma_joinid", "feature_id", "feature_name"]
            )
            if vb is not None:
                vocabulary = json.loads(vb)
                symbols = set(vocabulary) if isinstance(vocabulary, (dict, list)) else set()
                if not symbols:
                    raise ValueError("Unrecognized scGPT vocabulary JSON")
                var = var[var.feature_name.astype(str).isin(symbols)]
            var = var.drop_duplicates("feature_name").sort_values("soma_joinid")
            if len(var) < 100:
                raise ValueError("Too few unique genes for scGPT/PCA")
            print(
                f"Fetching ONLY {len(metadata):,} selected raw-count cells; {len(var):,} fixed genes...",
                flush=True,
            )
            adata = cellxgene_census.get_anndata(
                opened,
                "homo_sapiens",
                obs_coords=metadata.soma_joinid.to_numpy(),
                var_coords=var.soma_joinid.to_numpy(),
                obs_column_names=["soma_joinid", "dataset_id", "donor_id"],
                var_column_names=["soma_joinid", "feature_id", "feature_name"],
            )
            adata = _raw(adata, metadata)
            adata.write_h5ad(raw_path)
            metadata.to_parquet(meta_path)
    coverage = _coverage(metadata, expected_counts)
    counts = (
        metadata.groupby(["population", "disease", "donor_id"], observed=True)
        .size()
        .rename("sampled_cells")
        .reset_index()
    )
    counts.to_csv(data / "selected_donor_cell_counts.csv", index=False)
    result_provenance = {
        "config": config,
        "source_metadata": provenance,
        "dataset_inventory_verified": True,
        "donor_coverage": coverage,
        "cells": adata.n_obs,
        "genes": adata.n_vars,
        "counts_are_raw": True,
        "minimum_selected_cells_per_donor": int(counts.sampled_cells.min()),
        "alignment": "observation_joinid with donor, ethnicity and diagnosis equality checks",
        "ordered_soma_joinid_sha256": hashlib.sha256(
            metadata.soma_joinid.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
        "original_scgpt_results_modified": False,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    _json(data / "preparation_provenance.json", result_provenance)
    print(json.dumps(result_provenance, indent=2), flush=True)
    return {
        "adata": adata,
        "obs": adata.obs.copy(),
        "coverage": coverage,
        "provenance": result_provenance,
        "output_directory": output,
    }
