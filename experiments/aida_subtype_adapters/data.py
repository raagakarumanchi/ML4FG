"""Read the two original AIDA subtype inputs without changing either cache."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fine_label_scgpt_diagnostic import SOURCE_POPULATIONS, TASKS

from .encoder import CHECKPOINT_SHA256, tokenize
from .report import BUDGETS

TASK_DIRS = {"B_4way": "b4_task", "CD4_5way": "cached_tasks"}
SEEDS = (0, 1, 2)
ROW_KEYS = ["soma_joinid", "observation_joinid", "donor_id", "population", "split"]
BASELINE_KEYS = ["soma_joinid", "donor_id", "population", "split"]


@dataclass
class TaskData:
    task: str
    obs: pd.DataFrame
    embeddings: np.ndarray
    labels: tuple[str, ...]
    y: np.ndarray
    source_train: np.ndarray
    source_val: np.ndarray
    query: np.ndarray
    class_weights: np.ndarray
    support_draws: dict[int, tuple[str, ...]]
    historical: pd.DataFrame
    model_dir: Path
    provenance: dict

    def support_ids(self, budget: int, seed: int) -> tuple[str, ...]:
        if budget == 0 and seed == -1:
            return ()
        if budget not in BUDGETS[1:] or seed not in self.support_draws:
            raise ValueError(f"Unknown support setting: {budget=} {seed=}")
        return self.support_draws[seed][:budget]

    def fit_mask(self, budget: int, seed: int) -> np.ndarray:
        return self.source_train | self.obs.donor_id.isin(self.support_ids(budget, seed)).to_numpy()


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _matching_rows(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], context: str) -> None:
    if len(left) != len(right) or any(not np.array_equal(left[key], right[key]) for key in keys):
        raise ValueError(f"Original {context} row identity or order differs.")


def _lookup(original, target, context: str) -> np.ndarray:
    index = pd.Index(original)
    if not index.is_unique or index.hasnans:
        raise ValueError(f"Original {context} has missing or duplicated IDs.")
    positions = index.get_indexer(target)
    if (positions < 0).any():
        raise ValueError(f"Original {context} lacks some required rows or columns.")
    return positions


def _b4_extra(fine_dir: Path, obs: pd.DataFrame):
    """Find the additional B-cell embeddings for this ordered sample."""
    from aida_author_metadata import AIDA_DATASET_ID

    matches = []
    for path in (fine_dir / "b4_embeddings").glob("extra_scgpt_*/manifest.json"):
        manifest = _read_json(path)
        identity = manifest["identity"]
        if identity["model_files_sha256"] != CHECKPOINT_SHA256:
            continue
        rows_path = path.parent / "scgpt_extra_embeddings_rows.csv"
        if _sha(rows_path) != identity["rows_sha256"]:
            raise ValueError("B-cell embedding rows differ from their manifest.")
        rows = pd.read_csv(rows_path)
        if not np.array_equal(rows.soma_joinid, obs.soma_joinid):
            continue
        _matching_rows(rows, obs, ["donor_id"], "additional B-cell embedding")
        if not rows.dataset_id.eq(AIDA_DATASET_ID).all():
            raise ValueError("Additional B-cell embeddings include non-AIDA cells.")
        matches.append((path.parent / "scgpt_extra_embeddings.npy", manifest))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching B-cell cache, found {len(matches)}.")
    path, manifest = matches[0]
    if _sha(path) != manifest["embeddings_sha256"]:
        raise ValueError("B-cell embeddings differ from their manifest.")
    features = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(features.shape) != manifest["shape"] or len(features) != len(obs):
        raise ValueError("Unexpected B-cell embedding shape.")
    return features, manifest


def _validate_historical(task: TaskData, historical_budgets: list[int]) -> None:
    expected = {(0, -1)} | {
        (budget, seed) for budget in historical_budgets if budget for seed in SEEDS
    }
    saved = task.historical
    actual = set(zip(saved.support_donors_requested, saved.support_seed, strict=True))
    if actual != expected or len(saved) != len(expected):
        raise ValueError("The archived frozen classifier metrics do not cover the original draws.")
    sizes = {
        "source_train_cells": task.source_train.sum(),
        "source_val_cells": task.source_val.sum(),
        "query_cells": task.query.sum(),
        "query_donors": task.obs.loc[task.query, "donor_id"].nunique(),
    }
    for column, expected_size in sizes.items():
        if not saved[column].eq(expected_size).all():
            raise ValueError(f"Original task membership no longer matches archived {column}.")
    for row in saved.itertuples(index=False):
        budget, seed = row.support_donors_requested, row.support_seed
        selected = [] if budget == 0 else task.support_draws[seed][:budget]
        support = task.obs.donor_id.isin(selected)
        if (
            support.sum() != row.support_cells
            or task.obs.loc[support, "donor_id"].nunique() != row.support_donors_with_task_cells
        ):
            raise ValueError(f"Archived support membership differs for {budget=} {seed=}.")


def load_task(task: str, baseline_dir, fine_dir) -> TaskData:
    """Load original ordered cells, cached features, donor roles and support orders.

    Each result row retains its ordinal in the original encoder input. The
    broad and additional B-cell encoder streams had independent RNG state.
    """
    if task not in TASK_DIRS:
        raise ValueError(f"Unknown subtype task {task!r}; choose {tuple(TASK_DIRS)}.")
    base, fine = Path(baseline_dir), Path(fine_dir)
    previous = fine / TASK_DIRS[task]
    config = _read_json(previous / "config.json")
    prep_config = _read_json(fine / "data/preparation_provenance.json")
    label_column, label_order = TASKS[task]
    if (
        config["tasks"][task] != [label_column, label_order]
        or config["source_populations"] != SOURCE_POPULATIONS
    ):
        raise ValueError(
            "The saved task labels or source populations differ from the original protocol."
        )

    splits = pd.read_csv(base / "data/splits.csv")
    embedding_rows_path = base / "embeddings/scgpt_cls_embeddings_rows.csv"
    expected_rows_hash = prep_config["baseline_file_manifest"][
        "embeddings/scgpt_cls_embeddings_rows.csv"
    ]["sha256"]
    if _sha(embedding_rows_path) != expected_rows_hash:
        raise ValueError(
            "Broad frozen scGPT row manifest differs from the original subtype inputs."
        )
    embedding_rows = pd.read_csv(embedding_rows_path)
    if len(splits) != prep_config["baseline_rows"] or not splits.soma_joinid.is_unique:
        raise ValueError("The original broad split has unexpected rows.")
    _matching_rows(splits, embedding_rows, ["soma_joinid"], "broad split and embedding")
    broad = np.load(base / "embeddings/scgpt_cls_embeddings.npy", mmap_mode="r", allow_pickle=False)
    dimensions = config["embedding_shape"][1]
    if broad.shape != (len(splits), dimensions):
        raise ValueError("The broad frozen embedding cache has unexpected dimensions.")

    fine_obs = pd.read_parquet(fine / "data/fine_obs_cached.parquet")
    rows_digest = hashlib.sha256(fine_obs.soma_joinid.to_numpy(dtype="<i8").tobytes()).hexdigest()
    if (
        rows_digest != prep_config["ordered_aida_soma_joinid_sha256"]
        or len(fine_obs) != prep_config["cached_aida_rows"]
    ):
        raise ValueError("The saved AIDA metadata differs in cell identities or their order.")
    aida_rows = np.flatnonzero(splits.dataset.eq("AIDA"))
    _matching_rows(splits.iloc[aida_rows], fine_obs, BASELINE_KEYS, "AIDA baseline metadata")
    if not np.array_equal(aida_rows, fine_obs.baseline_embedding_row):
        raise ValueError("AIDA metadata does not identify the original broad embedding rows.")

    b4 = task == "B_4way"
    selected = pd.read_parquet(fine / "data/b4_evaluation_obs.parquet") if b4 else fine_obs
    if b4:
        plan = pd.read_parquet(fine / "data/b4_sample_plan.parquet")
        _matching_rows(
            selected, plan, ROW_KEYS + [label_column, "cached_input_row"], "B-cell sample plan"
        )
        b_orig = prep_config["b_sampling"]
        if (
            len(selected) != b_orig["sampled_cells"]
            or selected.cached_input_row.lt(0).sum() != b_orig["missing_cells"]
        ):
            raise ValueError("The original B4 plan has unexpected row counts.")
    input_rows = previous / "input_rows.csv"
    if _sha(input_rows) != config["input_row_hash"]:
        raise ValueError("The original subtype input-row CSV differs from its recorded hash.")
    _matching_rows(
        selected,
        pd.read_csv(input_rows, keep_default_na=False),
        ROW_KEYS,
        "subtype diagnostic input",
    )

    thai = selected.population.eq("Thai")
    thai_partitions = (
        selected.loc[thai].groupby("split", observed=True).donor_id.nunique().to_dict()
    )
    if thai_partitions != config["thai_donor_counts"] or thai_partitions != {
        "train": 35,
        "val": 6,
        "test": 18,
    }:
        raise ValueError("Thai donors differ from the original 35/6/18 split.")
    support_pool = sorted(selected.loc[thai & selected.split.eq("train"), "donor_id"].unique())
    support_draws = {
        int(seed): tuple(ids)
        for seed, ids in _read_json(previous / "support_donor_draws.json").items()
    }
    if set(support_draws) != set(SEEDS) or any(
        ids != tuple(np.random.default_rng(seed).permutation(support_pool))
        for seed, ids in support_draws.items()
    ):
        raise ValueError("Archived donor orders differ from the original nested support draws.")

    obs = selected.loc[selected[label_column].isin(label_order)].copy().reset_index(drop=True)
    if not obs.soma_joinid.is_unique or not obs.dataset.eq("AIDA").all():
        raise ValueError("Every task row must have a unique AIDA cell identifier.")
    reused = obs.cached_input_row.ge(0).to_numpy() if b4 else np.ones(len(obs), dtype=bool)
    if b4 and len(obs) != len(selected):
        raise ValueError("Unexpected labels in the original sampled B-cell cohort.")
    cached_obs = obs.loc[reused]
    if b4:
        reused_fine = fine_obs.iloc[cached_obs.cached_input_row.to_numpy(dtype=np.int64)]
        _matching_rows(reused_fine, cached_obs, ROW_KEYS + [label_column], "reused B-cell metadata")
        broad_indices = reused_fine.baseline_embedding_row.to_numpy(dtype=np.int64)
    else:
        broad_indices = obs.baseline_embedding_row.to_numpy(dtype=np.int64)

    obs["encode_origin"] = np.where(reused, "baseline", "b4_extra")
    obs["encode_source_row"] = -1
    obs.loc[reused, "encode_source_row"] = broad_indices
    embeddings = np.empty((len(obs), dimensions), dtype=np.float32)
    embeddings[reused] = broad[broad_indices]

    if b4:
        extra_features, manifest = _b4_extra(fine, obs.loc[~reused])
        embeddings[~reused] = extra_features
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite scGPT embeddings.")

    source = obs.population.isin(SOURCE_POPULATIONS)
    train = (source & obs.split.eq("train")).to_numpy()
    validation = (source & obs.split.eq("val")).to_numpy()
    query = (obs.population.eq("Thai") & obs.split.eq("test")).to_numpy()
    role_counts = obs.groupby("donor_id", observed=True)[["population", "split"]].nunique()
    if not role_counts.eq(1).all().all():
        raise ValueError("A donor appears in multiple populations or train/validation/query roles.")
    labels = tuple(label_order)
    y = pd.Categorical(obs[label_column], categories=labels).codes.astype(np.int64)
    train_counts = np.bincount(y[train], minlength=len(labels))
    if (train_counts == 0).any() or not validation.any() or len(np.unique(y[query])) != len(labels):
        raise ValueError("Original training, validation, or query class coverage differs.")
    historical = pd.read_csv(previous / "summary.csv")
    historical = historical.loc[historical.task.eq(task) & historical.method.eq("scGPT+LR")].copy()
    provenance = {
        "baseline_input_rows_sha256": expected_rows_hash,
        "original_task_rows_sha256": config["input_row_hash"],
        "ordered_aida_soma_joinid_sha256": rows_digest,
        "historical_summary_sha256": _sha(previous / "summary.csv"),
        "support_draws_sha256": _sha(previous / "support_donor_draws.json"),
        "original_probe_config": config,
    }
    if b4:
        provenance["extra_embedding_sha256"] = manifest["embeddings_sha256"]
    class_weights = train_counts.sum() / (len(labels) * train_counts)
    result = TaskData(
        task,
        obs,
        embeddings,
        labels,
        y,
        train,
        validation,
        query,
        class_weights,
        support_draws,
        historical,
        base / "model/scGPT_human",
        provenance,
    )
    _validate_historical(result, config["support_budgets"])
    return result


def task_tokens(baseline_dir, fine_dir):
    """Replay both original token streams before selecting the task-specific rows."""
    import anndata as ad

    cohorts = [load_task(name, baseline_dir, fine_dir) for name in TASK_DIRS]
    donor_sets = [set(task.obs.loc[task.query, "donor_id"]) for task in cohorts]
    if len(donor_sets[0]) != 18 or donor_sets[0] != donor_sets[1]:
        raise ValueError("Both tasks must use the same 18 held-out Thai donors.")

    # Reproduce the original random sampling order, including cells outside each task.
    indices = [
        task.obs.loc[task.obs.encode_origin.eq("baseline"), "encode_source_row"].to_numpy()
        for task in cohorts
    ]
    union = np.unique(np.concatenate(indices))
    splits = pd.read_csv(baseline_dir / "data/splits.csv")
    broad = ad.read_h5ad(baseline_dir / "data/counts_subset.h5ad", backed="r")
    try:
        order = _lookup(broad.obs.soma_joinid, splits.soma_joinid, "broad count cache")
        _matching_rows(broad.obs.iloc[order], splits, ["donor_id"], "broad count cache")
        features = broad.var[["soma_joinid", "feature_id", "feature_name"]].copy()
        shared = tokenize(
            broad,
            cohorts[0].model_dir,
            rows=union,
            source_order=order,
            batch_size=128,
            chunk=10_000,
            workers=12,
        )
    finally:
        broad.file.close()

    for task, rows in zip(cohorts, indices, strict=True):
        cached = np.searchsorted(union, rows)
        if task.task == "CD4_5way":
            yield task, tuple(array[cached] for array in shared)
            continue

        reused = np.flatnonzero(task.obs.encode_origin.eq("baseline"))
        missing = np.flatnonzero(task.obs.encode_origin.eq("b4_extra"))
        extra = ad.read_h5ad(fine_dir / "data/b4_missing_raw_counts.h5ad", backed="r")
        try:
            obs = task.obs.iloc[missing]
            order = _lookup(extra.obs.soma_joinid, obs.soma_joinid, "additional B cells")
            genes = _lookup(extra.var.soma_joinid, features.soma_joinid, "additional B-cell genes")
            _matching_rows(extra.obs.iloc[order], obs, ["donor_id"], "additional B cells")
            _matching_rows(
                extra.var.iloc[genes], features, ["feature_id", "feature_name"], "B-cell genes"
            )
            extras = tokenize(
                extra,
                task.model_dir,
                source_order=order,
                column_order=genes,
                batch_size=64,
                chunk=2_000,
                workers=12,
            )
        finally:
            extra.file.close()
        tokens = tuple(
            torch.empty((len(task.obs), array.shape[1]), dtype=array.dtype) for array in shared
        )
        for output, common, additional in zip(tokens, shared, extras, strict=True):
            output[reused] = common[cached]
            output[missing] = additional
        del extras, additional
        yield task, tokens
        del tokens, output
