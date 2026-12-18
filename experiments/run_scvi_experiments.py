"""Compare source-trained scVI with frozen scGPT on the same cells and donor splits."""

import gc
import json
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/ML4FG")
BASELINE = ROOT / "scgpt_baseline/full"
FINE = ROOT / "scgpt_fine_labels/2026-11-13"
LUPUS = ROOT / "scgpt_lupus/2026-11-13"
OUTPUT = ROOT / "scgpt_scvi/2026-11-13"


def snapshot():
    from prepare_fine_label_cache import _baseline_manifest

    return {str(root): _baseline_manifest(root) for root in [BASELINE, FINE, LUPUS]}


def start():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before = snapshot()
    (OUTPUT / "original_files_before.json").write_text(json.dumps(before, indent=2))
    print("Original experiments protected:", sum(map(len, before.values())), "files", flush=True)
    return before


def _cached_embeddings(adata, root):
    """Read and verify an existing scGPT cache without importing or fitting scGPT."""
    import numpy as np
    import pandas as pd
    from embed_missing_scgpt import _hash_csr, _hash_file

    candidates = list(root.glob("extra_scgpt_*/manifest.json"))
    matches = []
    for manifest_path in candidates:
        cache = manifest_path.parent
        rows = pd.read_csv(cache / "scgpt_extra_embeddings_rows.csv")
        if np.array_equal(rows.soma_joinid.to_numpy(), adata.obs.soma_joinid.to_numpy()):
            matches.append((cache, rows, json.loads(manifest_path.read_text())))
    if len(matches) != 1:
        raise ValueError(f"Expected one exact cached scGPT row manifest, found {len(matches)} in {root}")
    cache, rows, manifest = matches[0]
    assert np.array_equal(rows.donor_id.astype(str).to_numpy(), adata.obs.donor_id.astype(str).to_numpy())
    genes = (
        pd.read_csv(cache / "scgpt_extra_genes.csv") if (cache / "scgpt_extra_genes.csv").exists() else None
    )
    if genes is None:
        gene_paths = list(cache.glob("*gene*.csv"))
        if len(gene_paths) != 1:
            raise ValueError("Missing unique cached gene-token manifest")
        genes = pd.read_csv(gene_paths[0])
    columns = genes.input_column.to_numpy(dtype=int)
    assert np.array_equal(
        genes.feature_name.astype(str).to_numpy(), adata.var.feature_name.iloc[columns].astype(str).to_numpy()
    )
    identity = manifest["identity"]
    raw = adata.X[:, columns].astype(np.float32).tocsr(copy=True)
    raw.sum_duplicates()
    raw.sort_indices()
    assert _hash_csr(raw) == identity["raw_model_input_sha256"]
    assert _hash_file(cache / "scgpt_extra_embeddings_rows.csv") == identity["rows_sha256"]
    gene_file = next(cache.glob("*gene*.csv"))
    assert _hash_file(gene_file) == identity["gene_tokens_sha256"]
    path = cache / "scgpt_extra_embeddings.npy"
    assert _hash_file(path) == manifest["embeddings_sha256"]
    E = np.load(path)
    assert E.shape == (len(adata), 512) and np.isfinite(E).all()
    return E, cache / "scgpt_extra_embeddings_rows.csv"


def run_lupus():
    import anndata as ad
    import pandas as pd
    from lupus_baselines import run_lupus_baselines

    a = ad.read_h5ad(LUPUS / "data/raw_counts.h5ad")
    # Raw cache and embedding manifests carry independent stable Census identities.
    E, rows = _cached_embeddings(a, LUPUS / "embeddings")
    result = run_lupus_baselines(a, E, OUTPUT / "lupus", representation="scvi", embedding_rows=rows)
    old = pd.read_csv(LUPUS / "results/donor_predictions.csv")
    new = result["predictions"]
    keys = ["method", "support_donors_requested", "support_seed", "donor_id"]
    check = old[old.method.eq("scGPT+LR")].merge(
        new[new.method.eq("scGPT+LR")], on=keys, validate="one_to_one", suffixes=("_old", "_new")
    )
    assert len(check) == len(old[old.method.eq("scGPT+LR")])
    assert (check.y_pred_old == check.y_pred_new).all()
    assert (abs(check.p_SLE_old - check.p_SLE_new) < 1e-7).all()
    (OUTPUT / "lupus/scgpt_preservation_check.json").write_text(
        json.dumps({"identical_predictions": True, "rows": len(check)}, indent=2)
    )

    del a, E, result
    gc.collect()


def run_fine():
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from fine_label_scgpt_diagnostic import run_diagnostics
    from prepare_fine_label_cache import prepare_cached_fine_data

    p = prepare_cached_fine_data(
        BASELINE,
        OUTPUT / "fine_inputs",
        census_bridge=pd.read_parquet(FINE / "data/aida_census_bridge_2025-11-08.parquet"),
        author_obs=pd.read_parquet(FINE / "data/aida_author_obs_f89a12c2.parquet"),
    )
    run_diagnostics(
        p["fine_obs"],
        p["E_fine"],
        p["X_fine"],
        p["var_fine"],
        OUTPUT / "fine_cached",
        representation="scvi",
        max_iter=2000,
        task_names=["CD4_5way", "CD8_3way", "gdT_2way", "NK_2way"],
    )
    plan, missing, var = p["b4_plan"], p["b4_missing"], p["var_fine"]
    old_plan = pd.read_parquet(FINE / "data/b4_evaluation_obs.parquet")
    assert np.array_equal(plan.soma_joinid.to_numpy(), old_plan.soma_joinid.to_numpy())
    extra = ad.read_h5ad(FINE / "data/b4_missing_raw_counts.h5ad")
    ri = pd.Index(extra.obs.soma_joinid).get_indexer(missing.soma_joinid)
    ci = pd.Index(extra.var.soma_joinid).get_indexer(var.soma_joinid)
    assert (ri >= 0).all() and (ci >= 0).all() and len(extra) == len(missing)
    extra = extra[ri, ci].copy()
    assert np.array_equal(extra.obs.donor_id.astype(str).to_numpy(), missing.donor_id.astype(str).to_numpy())
    for key in ["feature_id", "feature_name"]:
        assert np.array_equal(extra.var[key].astype(str).to_numpy(), var[key].astype(str).to_numpy())
    E_extra, _ = _cached_embeddings(extra, FINE / "b4_embeddings")
    reused = plan.cached_input_row.ge(0).to_numpy()
    rows = plan.loc[reused, "cached_input_row"].to_numpy(dtype=int)
    E = np.empty((len(plan), 512), np.float32)
    E[reused] = p["E_fine"][rows]
    E[~reused] = E_extra
    X = sp.vstack([p["X_fine"][rows], sp.csr_matrix(extra.X)], format="csr")
    order = np.concatenate([np.flatnonzero(reused), np.flatnonzero(~reused)])
    X = X[np.argsort(order)].tocsr()
    assert np.array_equal(plan.loc[~reused, "soma_joinid"], missing.soma_joinid)
    run_diagnostics(
        plan, E, X, var, OUTPUT / "fine_b4", representation="scvi", max_iter=2000, task_names=["B_4way"]
    )
    # Baseline LR fits were independently checked at max_iter=2000 previously.
    records = []
    for old_folder, new_folder in [("cached_tasks", "fine_cached"), ("b4_task", "fine_b4")]:
        old = pd.read_csv(FINE / old_folder / "summary.csv")
        new = pd.read_csv(OUTPUT / new_folder / "summary.csv")
        keys = ["task", "method", "support_donors_requested", "support_seed"]
        paired = old[old.method.eq("scGPT+LR")].merge(
            new[new.method.eq("scGPT+LR")], on=keys, validate="one_to_one", suffixes=("_old", "_new")
        )
        assert len(paired) == len(old[old.method.eq("scGPT+LR")])
        for _, row in paired.iterrows():
            records.append(
                {
                    **{k: row[k] for k in keys},
                    "old_macro_f1": row.macro_f1_old,
                    "new_macro_f1": row.macro_f1_new,
                    "difference": row.macro_f1_new - row.macro_f1_old,
                }
            )
    pd.DataFrame(records).to_csv(OUTPUT / "scgpt_fine_reproduction.csv", index=False)


def finish(before):
    import importlib.metadata as md

    import pandas as pd

    after = snapshot()
    assert after == before, "An original experiment artifact changed"
    (OUTPUT / "original_results_preserved.json").write_text(
        json.dumps({"verified_unchanged": True, "file_count": sum(map(len, before.values()))}, indent=2)
    )
    fine = pd.concat(
        [pd.read_csv(OUTPUT / f / "summary.csv") for f in ["fine_cached", "fine_b4"]], ignore_index=True
    )
    fine.to_csv(OUTPUT / "fine_summary.csv", index=False)
    means = fine.groupby(["task", "support_donors_requested", "method"]).macro_f1.mean().unstack("method")
    means.to_csv(OUTPUT / "fine_mean_macro_f1.csv")
    lupus = pd.read_csv(OUTPUT / "lupus/summary.csv")
    lm = (
        lupus[lupus.evaluation.eq("Asian_query")]
        .groupby(["support_donors_requested", "method"])[["macro_f1", "auroc", "auprc"]]
        .mean()
    )
    lm.to_csv(OUTPUT / "lupus_mean_query_metrics.csv")
    (OUTPUT / "run_environment.json").write_text(
        json.dumps(
            {
                p: md.version(p)
                for p in ["scvi-tools", "torch", "scanpy", "numpy", "pandas", "anndata", "lightning"]
            },
            indent=2,
        )
    )
    return means, lm
