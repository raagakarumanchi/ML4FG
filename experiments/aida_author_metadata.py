"""Read AIDA author labels without downloading the expression matrix.

Dependencies: pandas, numpy, h5py, fsspec, aiohttp.  Attaching labels to
Census-derived baseline cells additionally requires cellxgene-census unless
the caller supplies an already-read Census bridge.

Never align the downloaded source metadata by row position or by soma_joinid:
the latter identifies rows only within a particular Census release.  The
source file's observation_joinid is the bridge to the pinned Census release.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import fsspec
import h5py
import numpy as np
import pandas as pd

AIDA_DATASET_ID = "c838aec3-03ef-4398-b882-0e3912abfff0"
AIDA_VERSION_ID = "f89a12c2-7a3b-415b-ab87-bbc550fe17f4"
AIDA_AUTHOR_URL = f"https://datasets.cellxgene.cziscience.com/{AIDA_VERSION_ID}.h5ad"
CENSUS_VERSION = "2025-11-08"
AUTHOR_COLUMNS = (
    "observation_joinid",
    "donor_id",
    "self_reported_ethnicity",
    "is_primary_data",
    "author_cell_type",
    "Annotation_Level1",
    "Annotation_Level2",
    "Annotation_Level3",
    "Annotation_Level4",
    "cell_type",
)


def _read_column(node: h5py.Dataset | h5py.Group):
    """Decode an AnnData obs dataset or categorical, preserving missing codes."""
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
    if "categories" in node and "codes" in node:
        categories = _read_column(node["categories"])
        codes = node["codes"][:]
        return pd.Categorical.from_codes(
            codes,
            categories=categories,
            ordered=bool(node.attrs.get("ordered", False)),
        )
    raise ValueError(f"Unsupported AnnData metadata encoding at {node.name}")


def read_author_obs(
    url: str = AIDA_AUTHOR_URL,
    columns: Sequence[str] = AUTHOR_COLUMNS,
    *,
    block_size: int = 1024 * 1024,
) -> pd.DataFrame:
    """Return source .obs indexed by source_obs_name using HTTP range reads.

    Only HDF5 metadata and selected .obs arrays are read; X, raw/X, embeddings,
    and other expression arrays are never accessed.  The returned frame may
    be cached by the caller, for example with to_parquet().
    """
    with (
        fsspec.open(
            url,
            "rb",
            block_size=block_size,
            cache_type="blockcache",
            cache_options={"maxblocks": 256},
        ).open() as remote,
        h5py.File(remote, "r") as handle,
    ):
        obs = handle["obs"]
        missing = set(columns) - set(obs)
        if missing:
            raise ValueError(f"Source is missing obs fields: {sorted(missing)}")
        index_key = obs.attrs.get("_index", "_index")
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        frame = pd.DataFrame(
            {column: _read_column(obs[column]) for column in columns},
            index=pd.Index(_read_column(obs[index_key]), name="source_obs_name"),
        )
    if not frame.index.is_unique:
        raise ValueError("AIDA source obs names are not unique")
    if "observation_joinid" in frame:
        key = frame["observation_joinid"]
        if key.isna().any() or not key.is_unique:
            raise ValueError("AIDA source observation_joinid is missing or duplicated")
    frame.attrs.update(source_url=url, dataset_id=AIDA_DATASET_ID)
    return frame


def attach_author_labels(
    cells: pd.DataFrame,
    *,
    census=None,
    census_version: str = CENSUS_VERSION,
    author_obs: pd.DataFrame | None = None,
    census_bridge: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach labels to AIDA-only baseline rows, preserving their order/index.

    cells must contain unique soma_joinid and donor_id from census_version.
    Provide an open census to reuse a connection, or let this function open
    the pinned release.  For offline reuse, census_bridge must contain
    soma_joinid, observation_joinid, dataset_id and donor_id for those cells.
    Missing joins or disagreements raise errors; no heuristic alignment or
    silently dropped cells is permitted.
    """
    required = {"soma_joinid", "donor_id"}
    if required - set(cells):
        raise ValueError(f"cells needs columns {sorted(required)}")
    if cells.empty:
        raise ValueError("No AIDA cells were supplied")
    if cells["soma_joinid"].isna().any() or not cells["soma_joinid"].is_unique:
        raise ValueError("Baseline soma_joinid must be unique and non-missing")
    if "dataset" in cells and not cells["dataset"].eq("AIDA").all():
        raise ValueError("Pass only AIDA rows; OneK1K has no AIDA author labels")

    keys = ["soma_joinid", "observation_joinid", "dataset_id", "donor_id"]
    if census_bridge is None:
        import cellxgene_census

        context = (
            nullcontext(census)
            if census is not None
            else cellxgene_census.open_soma(census_version=census_version)
        )
        with context as opened:
            census_bridge = cellxgene_census.get_obs(
                opened,
                "homo_sapiens",
                coords=np.sort(cells["soma_joinid"].to_numpy()),
                column_names=keys,
            )
    if set(keys) - set(census_bridge):
        raise ValueError(f"Census bridge needs columns {keys}")
    bridge = census_bridge[keys].copy()
    if not bridge["soma_joinid"].is_unique:
        raise ValueError("Duplicate soma_joinid values in Census bridge")
    bridge = bridge.set_index("soma_joinid").reindex(cells["soma_joinid"])
    if bridge[keys[1:]].isna().any().any():
        raise ValueError("Some baseline cells are missing from the pinned Census bridge")
    if not bridge["dataset_id"].eq(AIDA_DATASET_ID).all():
        raise ValueError("Census bridge contains cells outside the AIDA dataset")
    if not bridge["observation_joinid"].is_unique:
        raise ValueError("Duplicate observation_joinid values in Census bridge")
    if not np.array_equal(
        bridge["donor_id"].astype(str).to_numpy(),
        cells["donor_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Baseline and pinned Census donor IDs disagree")

    if author_obs is None:
        author_obs = read_author_obs()
    if "observation_joinid" not in author_obs:
        raise ValueError("author_obs needs observation_joinid")
    if not author_obs["observation_joinid"].is_unique:
        raise ValueError("Duplicate observation_joinid values in author metadata")
    lookup = author_obs.copy()
    lookup["source_obs_name"] = author_obs.index.to_numpy()
    lookup = lookup.set_index("observation_joinid").reindex(bridge["observation_joinid"].to_numpy())
    if lookup["source_obs_name"].isna().any():
        missing = int(lookup["source_obs_name"].isna().sum())
        raise ValueError(
            f"{missing} Census cells do not match the source observation_joinid; "
            "check dataset versions rather than joining by row order"
        )
    if not np.array_equal(
        lookup["donor_id"].astype(str).to_numpy(),
        cells["donor_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Source author metadata and baseline donor IDs disagree")

    result = cells.copy()
    result["observation_joinid"] = bridge["observation_joinid"].to_numpy()
    renamed = {
        "donor_id": "author_donor_id",
        "self_reported_ethnicity": "author_ethnicity",
        "cell_type": "author_source_cell_type",
    }
    for column in lookup:
        name = renamed.get(column, column)
        if name in result:
            raise ValueError(f"Refusing to overwrite existing baseline column {name}")
        result[name] = lookup[column].to_numpy()
    result.attrs.update(
        author_metadata_url=author_obs.attrs.get("source_url", AIDA_AUTHOR_URL),
        census_version=census_version,
        annotation_join="soma_joinid -> Census observation_joinid -> source observation_joinid",
    )
    return result
