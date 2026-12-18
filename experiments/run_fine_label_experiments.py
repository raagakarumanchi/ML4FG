"""Fit frozen scGPT and PCA probes on five AIDA subtype tasks."""

from pathlib import Path

BASELINE = Path("/content/drive/MyDrive/ML4FG/scgpt_baseline/full")
OUTPUT = Path("/content/drive/MyDrive/ML4FG/scgpt_fine_labels/2026-11-13")


def prepare():
    from prepare_fine_label_cache import prepare_cached_fine_data

    print("Preparing exact cell alignment and finer author labels...", flush=True)
    return prepare_cached_fine_data(BASELINE, OUTPUT)


def run_cached(prepared):
    from fine_label_scgpt_diagnostic import run_diagnostics

    return run_diagnostics(
        prepared["fine_obs"],
        prepared["E_fine"],
        prepared["X_fine"],
        prepared["var_fine"],
        OUTPUT / "cached_tasks",
        task_names=["CD4_5way", "CD8_3way", "gdT_2way", "NK_2way"],
    )


def prepare_b4(prepared):
    import anndata as ad
    import cellxgene_census
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from embed_missing_scgpt import embed_new_cells

    plan = prepared["b4_plan"].copy()
    missing = prepared["b4_missing"].copy()
    var = prepared["var_fine"]
    cache = OUTPUT / "data"
    path = cache / "b4_missing_raw_counts.h5ad"
    if path.exists():
        extra = ad.read_h5ad(path)
    else:
        print(f"Fetching raw counts for {len(missing):,} newly sampled B cells...", flush=True)
        with cellxgene_census.open_soma(census_version="2025-11-08") as census:
            extra = cellxgene_census.get_anndata(
                census,
                "homo_sapiens",
                obs_coords=np.sort(missing.soma_joinid.to_numpy()),
                var_coords=np.sort(var.soma_joinid.to_numpy()),
                obs_column_names=["soma_joinid", "dataset_id", "donor_id"],
                var_column_names=["soma_joinid", "feature_id", "feature_name"],
            )
        extra.X = sp.csr_matrix(extra.X, dtype=np.float32)
        extra.write_h5ad(path)
    if not extra.obs.soma_joinid.is_unique or not extra.var.soma_joinid.is_unique:
        raise ValueError("Duplicate raw B-cell or feature identifiers")
    ri = pd.Index(extra.obs.soma_joinid).get_indexer(missing.soma_joinid)
    ci = pd.Index(extra.var.soma_joinid).get_indexer(var.soma_joinid)
    if (ri < 0).any() or (ci < 0).any() or len(extra) != len(missing):
        raise ValueError("B-cell raw-count cache does not match the fixed sample plan")
    extra = extra[ri, ci].copy()
    assert np.array_equal(extra.obs.soma_joinid.to_numpy(), missing.soma_joinid.to_numpy())
    assert np.array_equal(extra.obs.donor_id.astype(str).to_numpy(), missing.donor_id.astype(str).to_numpy())
    for column in ["feature_id", "feature_name"]:
        assert np.array_equal(extra.var[column].astype(str).to_numpy(), var[column].astype(str).to_numpy())
    extra.var_names = extra.var.feature_name.astype(str).to_numpy()
    extra_E = embed_new_cells(extra, BASELINE / "model/scGPT_human", OUTPUT / "b4_embeddings")
    reused = plan.cached_input_row.ge(0).to_numpy()
    reused_positions = np.flatnonzero(reused)
    new_positions = np.flatnonzero(~reused)
    assert np.array_equal(plan.loc[~reused, "soma_joinid"].to_numpy(), missing.soma_joinid.to_numpy())
    rows = plan.loc[reused, "cached_input_row"].to_numpy(dtype=np.int64)
    E = np.empty((len(plan), prepared["E_fine"].shape[1]), np.float32)
    E[reused_positions] = prepared["E_fine"][rows]
    E[new_positions] = extra_E
    X = sp.vstack([prepared["X_fine"][rows], sp.csr_matrix(extra.X)], format="csr")
    assembly_order = np.concatenate([reused_positions, new_positions])
    X = X[np.argsort(assembly_order)].tocsr()
    assert X.shape == (len(plan), len(var)) and E.shape[0] == len(plan)
    plan.to_parquet(cache / "b4_evaluation_obs.parquet")
    print(
        f"B4 ready: {len(plan):,} cells; {reused.sum():,} reused embeddings, {len(missing):,} new.",
        flush=True,
    )
    return plan, E, X, var


def run_b4(b4):
    from fine_label_scgpt_diagnostic import run_diagnostics

    return run_diagnostics(*b4, OUTPUT / "b4_task", task_names=["B_4way"])


def collect_results():
    import pandas as pd

    frames = []
    for folder in ["cached_tasks", "b4_task"]:
        path = OUTPUT / folder / "summary.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise RuntimeError("No measured results to collect")
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(OUTPUT / "all_task_summary.csv", index=False)
    grouped = summary.groupby(["task", "support_donors_requested", "method"]).macro_f1.agg(
        ["mean", "std", "min", "max"]
    )
    grouped.to_csv(OUTPUT / "all_task_mean_macro_f1.csv")
    return grouped
