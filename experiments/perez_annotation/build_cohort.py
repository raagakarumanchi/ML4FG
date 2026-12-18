"""Match PBMC labels and diagnosis across two training groups in Perez cohort 4.

Use the donor_splits.csv produced by the lupus baseline. Store output and the
download cache outside the repository. Requires Python 3.11+, NumPy, pandas,
SciPy and h5py.

python build_cohort.py --splits SPLIT_CSV --cache CACHE_DIR --output COHORT_DIR
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from source_ranges import ETAG, SIZE, SOURCE_URL, PerezRanges

SPLIT_SHA = "8761facb5dd3c12afae9a677253d97b996d8a3d19750a64130224f5d1a7278e5"
SEED = 20261204
VERSION = "c55dc602-d168-4d15-acc1-5de4f2f5d551"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def categorical(obs, key):
    node = obs[key]
    return pd.Categorical.from_codes(node["codes"][:], node["categories"].asstr()[:])


def select_cells(h5, split_path):
    if sha(split_path) != SPLIT_SHA:
        raise ValueError("Original split digest mismatch")
    splits = pd.read_csv(split_path, dtype={"donor_id": str})
    obs = h5["obs"]
    fields = {
        "donor_id": "donor_id",
        "population": "self_reported_ethnicity",
        "disease": "disease",
        "label": "author_cell_type",
        "cohort": "Processing_Cohort",
        "tissue": "tissue",
    }
    raw = pd.DataFrame({new: categorical(obs, key) for new, key in fields.items()})
    raw.index.name = "source_row"
    selected = raw.loc[raw["cohort"].eq("4.0") & raw.population.isin(["European American", "Asian"])].copy()
    if set(selected.tissue.astype(str)) != {"blood"}:
        raise ValueError(f"Unexpected tissue {selected.tissue.unique()}")
    if set(selected.disease.astype(str)) != {"systemic lupus erythematosus", "normal"}:
        raise ValueError("Unexpected diagnosis")
    selected["disease"] = selected.disease.map({"systemic lupus erythematosus": "SLE", "normal": "normal"})
    donor_info = selected[["donor_id", "population", "disease"]].drop_duplicates()
    check = donor_info.merge(splits, on="donor_id", validate="one_to_one", suffixes=("", "_split"))
    if (
        len(check) != 96
        or len(donor_info) != len(check)
        or len(splits) != len(check)
        or not np.array_equal(check.disease.eq("SLE"), check.y)
        or not np.array_equal(
            check.population.astype(str).replace({"European American": "European"}), check.population_split
        )
    ):
        raise ValueError("Public metadata disagree with original 96 donor identities or covariates.")
    rng = np.random.default_rng(SEED)
    role_for = {}
    pairs = {}

    def draw(disease, split):
        ids = check.loc[check.disease.eq(disease) & check.split.eq(split), "donor_id"].astype(str)
        return rng.permutation(sorted(ids))

    for disease, ntrain in (("normal", 10), ("SLE", 14)):
        within = draw(disease, "target_support_pool")
        if len(within) != ntrain + 2:
            raise ValueError("Target pool size differs")
        groups = [
            ("train", draw(disease, "source_train")[:ntrain], within[:ntrain]),
            ("val", draw(disease, "source_val")[:2], within[ntrain:]),
        ]
        for stage, cross, own in groups:
            for a, b in zip(cross, own, strict=True):
                role_for[a] = "cross_" + stage
                role_for[b] = "within_" + stage
                pairs[a] = b
    role_for.update({x: "query" for x in check.loc[check.split.eq("target_query"), "donor_id"]})
    selected["role"] = selected.donor_id.astype(str).map(role_for)
    population_coverage = (
        selected.groupby(["population", "label"], observed=True)
        .agg(cells=("label", "size"), donors=("donor_id", "nunique"))
        .reset_index()
    )
    work = selected.loc[selected.role.notna()].copy()
    developmental = (
        work.loc[work.role.ne("query")]
        .groupby(["role", "label"], observed=True)
        .donor_id.nunique()
        .unstack(fill_value=0)
    )
    # Fixed development-only rule. Require >= half of each population's available
    # training donors and at least two validation donors per population.
    labels = sorted(
        k
        for k in developmental.columns
        if min(developmental.loc[["cross_train", "within_train"], k]) >= 12
        and min(developmental.loc[["cross_val", "within_val"], k]) >= 2
    )
    if len(labels) < 2:
        raise ValueError("Fewer than two adequately supported shared labels")
    work = work.loc[work.label.isin(labels)]
    row_lists = work.groupby(["donor_id", "label"], observed=True).indices
    # Within each diagnosis-matched pair, sample equal numbers per label.
    positions = []
    for a, b in sorted(pairs.items()):
        for label in labels:
            left = row_lists.get((a, label), [])
            right = row_lists.get((b, label), [])
            n = min(10, len(left), len(right))
            positions.extend(rng.choice(left, n, replace=False))
            positions.extend(rng.choice(right, n, replace=False))
    query = work[work.role.eq("query")]
    for _, group in query.groupby("donor_id", observed=True, sort=True):
        positions.extend(work.index.get_indexer(rng.choice(group.index, min(200, len(group)), replace=False)))
    cells = work.iloc[sorted(positions)].reset_index().copy()
    if cells.source_row.duplicated().any() or (cells.role.eq("query").sum() != 4000):
        raise ValueError("Invalid selected rows or query size")
    if set(cells.loc[cells.role.eq("query"), "label"].astype(str)) != set(labels):
        raise ValueError("Frozen training label list not represented on the fixed query.")
    cell_counts = cells.groupby(["role", "label"], observed=True).size().unstack(fill_value=0)
    for stage in ("train", "val"):
        if not np.array_equal(cell_counts.loc["cross_" + stage], cell_counts.loc["within_" + stage]):
            raise ValueError("Unequal annotation sampling budgets")
    budgets = cells[["role", "donor_id", "disease"]].drop_duplicates()
    if budgets.groupby("donor_id", observed=True).size().max() != 1 or budgets.groupby(
        "role"
    ).size().to_dict() != {
        "query": 20,
        "cross_val": 4,
        "within_val": 4,
        "cross_train": 24,
        "within_train": 24,
    }:
        raise ValueError("Donor budget or assignment differs")
    qrows = cells.source_row.to_numpy()
    ids = np.empty(len(qrows), object)
    cell_ids = obs["observation_joinid"].asstr()
    for block in np.unique(qrows // 8192):
        keep = np.flatnonzero(qrows // 8192 == block)
        start = int(block) * 8192
        ids[keep] = cell_ids[start : start + 8192][qrows[keep] - start]
    cells.insert(0, "cell_id", ids)
    if not cells.cell_id.is_unique or cells.cell_id.isna().any() or cells.cell_id.astype(str).eq("").any():
        raise ValueError("Invalid author cell identities.")
    return cells, labels, population_coverage, cell_counts, budgets, len(selected)


def gather_counts(h5, remote, cells):
    group = h5["raw/X"]
    if group.attrs["encoding-type"] != "csr_matrix":
        raise ValueError("Expected raw CSR")
    ptr = group["indptr"][:]
    rows = cells.source_row.to_numpy()
    start = ptr[rows]
    length = ptr[rows + 1] - start
    if not (length > 0).all():
        raise ValueError("Empty raw-count row")
    outptr = np.r_[0, np.cumsum(length)].astype(np.int64)
    arrays = {}
    for field, dtype in (("data", np.float32), ("indices", np.int32)):
        ds = group[field]
        chunk = ds.chunks[0]
        first = start // chunk
        last = (start + length - 1) // chunk
        needed = sorted({k for a, b in zip(first, last) for k in range(a, b + 1)})
        spans = []
        for k in needed:
            desc = ds.id.get_chunk_info_by_coord((int(k) * chunk,))
            spans.append((desc.byte_offset, desc.size))
        remote.prefetch(spans)
        out = np.empty(outptr[-1], dtype)
        for j, (a, n) in enumerate(zip(start, length, strict=True)):
            out[outptr[j] : outptr[j + 1]] = ds[a : a + n]
        arrays[field] = out
    _, ngenes = group.attrs["shape"]
    counts = sparse.csr_matrix((arrays["data"], arrays["indices"], outptr), shape=(len(rows), ngenes))
    if (
        counts.data.size == 0
        or not np.isfinite(counts.data).all()
        or np.any(counts.data < 0)
        or not np.equal(counts.data, np.rint(counts.data)).all()
        or np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0)
        or counts.indices.min() < 0
        or counts.indices.max() >= ngenes
    ):
        raise ValueError("Invalid raw counts")
    var = h5["raw/var"]

    def names(key):
        n = var[key]
        return categorical(var, key).astype(str) if isinstance(n, h5py.Group) else n.asstr()[:]

    genes = pd.DataFrame({"feature_name": names("feature_name"), "feature_id": names("_index")})
    if (
        len(genes) != ngenes
        or not genes.feature_id.is_unique
        or genes[["feature_id", "feature_name"]].isna().any().any()
        or genes.feature_name.eq("").any()
    ):
        raise ValueError("Raw feature schema differs")
    return counts, genes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    private = root / "private"
    private.mkdir(exist_ok=True, parents=True, mode=0o700)
    done = root / "cohort.json"
    if done.exists():
        info = json.loads(done.read_text())
        if sha(args.splits) != SPLIT_SHA or any(
            sha(private / file) != v for file, v in info["file_sha256"].items()
        ):
            raise ValueError("Existing cohort files differ")
        print("Verified existing finished cohort", flush=True)
        return
    remote = PerezRanges(args.cache)
    with h5py.File(remote, "r", rdcc_nbytes=32 * 1024**2) as h5:
        cells, labels, coverage, balances, donors, nsource = select_cells(h5, args.splits)
        print(f"Frozen cohort: {len(cells)} cells, {len(labels)} labels, {len(donors)} donors", flush=True)
        cells.to_csv(private / "cells.csv.tmp", index=False)
        coverage.to_csv(root / "source_label_coverage.csv", index=False)
        balances.to_csv(root / "sampled_label_coverage.csv")
        counts, genes = gather_counts(h5, remote, cells)
    genes.to_csv(private / "genes.csv.tmp", index=False)
    with (private / "raw_counts.npz.tmp").open("wb") as file:
        sparse.save_npz(file, counts)
    outputs = ("raw_counts.npz", "genes.csv", "cells.csv")
    for name in outputs:
        (private / (name + ".tmp")).replace(private / name)
    class_donor = cells.groupby(["role", "label"], observed=True).donor_id.nunique().unstack(fill_value=0)
    class_donor.to_csv(root / "sampled_donor_coverage.csv")
    info = {
        "dataset_id": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
        "dataset_version": VERSION,
        "source_url": SOURCE_URL,
        "source_etag": ETAG,
        "source_bytes": SIZE,
        "source_matrix": "raw/X",
        "tissue": "blood",
        "processing_cohort": 4,
        "author_label_field": "author_cell_type",
        "seed": SEED,
        "eligible_population_cells": nsource,
        "source_donors": 96,
        "labels": labels,
        "cohort_cells": len(cells),
        "cohort_donors": len(donors),
        "gene_count": len(genes),
        "unique_gene_symbols": int(genes.feature_name.nunique()),
        "raw_nonzeros": int(counts.nnz),
        "donors_per_role_diagnosis": donors.groupby(["role", "disease"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index"),
        "cells_per_role": {k: int(v) for k, v in cells.groupby("role").size().items()},
        "split_sha256": SPLIT_SHA,
        "file_sha256": {name: sha(private / name) for name in outputs},
    }
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(done)
    print(f"Prepared {len(cells):,} cells and {len(genes):,} genes.")


if __name__ == "__main__":
    main()
