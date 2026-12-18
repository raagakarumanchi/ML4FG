"""Validate the Pérez cohort and pool scGPT cell embeddings for donor classification."""

import hashlib
import json
import math
import zlib
from contextlib import nullcontext
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


def _lupus_file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _lupus_verify(ok, message):
    if not ok:
        raise ValueError(message)


def _lupus_read_csv(path):
    return pd.read_csv(path, dtype={"donor_id": str}, keep_default_na=False)


def load_lupus_inputs(baseline_dir, model_dir):
    """Read and validate the exact baseline cohort, donor assignments and checkpoint."""
    baseline_dir, model_dir = Path(baseline_dir), Path(model_dir)
    data_dir, results_dir = baseline_dir / "data", baseline_dir / "results"
    manifests = list((baseline_dir / "embeddings").glob("extra_scgpt_*/manifest.json"))
    if len(manifests) != 1:
        raise ValueError(f"Expected one lupus embedding cache in {baseline_dir / 'embeddings'}")
    embedding_dir = manifests[0].parent
    paths = {
        "raw_counts": data_dir / "raw_counts.h5ad",
        "preparation": data_dir / "preparation_provenance.json",
        "baseline_config": results_dir / "config.json",
        "cell_rows": results_dir / "selected_cell_rows.csv",
        "donors": results_dir / "donor_splits.csv",
        "draws": results_dir / "support_donor_draws.json",
        "predictions": results_dir / "donor_predictions.csv",
        "embedding_manifest": embedding_dir / "manifest.json",
        "embedding_rows": embedding_dir / "scgpt_extra_embeddings_rows.csv",
        "gene_tokens": embedding_dir / "scgpt_extra_gene_tokens.csv",
    }
    checkpoint_paths = {name: model_dir / name for name in ("best_model.pt", "args.json", "vocab.json")}
    missing = [str(path) for path in [*paths.values(), *checkpoint_paths.values()] if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Mount the Drive with the original Lupus run and checkpoint. Missing: " + ", ".join(missing)
        )

    preparation = json.loads(paths["preparation"].read_text())
    baseline_config = json.loads(paths["baseline_config"].read_text())
    manifest = json.loads(paths["embedding_manifest"].read_text())
    identity = manifest["identity"]
    model_hashes = {name: _lupus_file_sha256(path) for name, path in checkpoint_paths.items()}
    _lupus_verify(model_hashes == identity["model_files_sha256"], "Checkpoint differs from historical scGPT")
    expected_shape = (18_979, 38_598)
    _lupus_verify(
        tuple(identity["model_input_shape"]) == expected_shape
        and (preparation["cells"], preparation["genes"]) == expected_shape,
        "Unexpected baseline cohort dimensions",
    )
    _lupus_verify(
        baseline_config["support_budgets_total_donors"] == [0, 1, 5, 20]
        and baseline_config["support_seeds"] == [0, 1, 2],
        "Unexpected original support design",
    )

    adata = ad.read_h5ad(paths["raw_counts"])
    _lupus_verify(adata.shape == expected_shape, "Unexpected raw-count dimensions")
    obs = adata.obs.reset_index(drop=True)
    cell_rows = _lupus_read_csv(paths["cell_rows"])
    embedding_rows = _lupus_read_csv(paths["embedding_rows"])
    _lupus_verify(
        len(cell_rows) == len(obs) == len(embedding_rows)
        and obs["soma_joinid"].is_unique
        and np.array_equal(cell_rows["input_row"].to_numpy(), np.arange(len(obs))),
        "Baseline cell manifest has incorrect row coverage",
    )
    ordered_ids = obs["soma_joinid"].to_numpy(dtype="<i8")
    _lupus_verify(
        hashlib.sha256(ordered_ids.tobytes()).hexdigest() == preparation["ordered_soma_joinid_sha256"],
        "H5AD cell order differs from recorded preparation",
    )
    input_row_hash = hashlib.sha256(
        cell_rows[["donor_id", "input_row"]].to_csv(index=False).encode()
    ).hexdigest()
    _lupus_verify(
        input_row_hash == baseline_config["input_row_sha256"],
        "Selected cell rows differ from historical analysis",
    )
    for column in ("soma_joinid", "donor_id", "dataset_id", "observation_joinid"):
        expected = obs[column].astype(str).to_numpy()
        _lupus_verify(
            np.array_equal(cell_rows[column].astype(str).to_numpy(), expected)
            and np.array_equal(embedding_rows[column].astype(str).to_numpy(), expected),
            f"Historical cell row mismatch in {column}",
        )
    _lupus_verify(
        _lupus_file_sha256(paths["embedding_rows"]) == identity["rows_sha256"]
        and _lupus_file_sha256(paths["gene_tokens"]) == identity["gene_tokens_sha256"],
        "Embedding row or gene manifest changed",
    )

    genes = adata.var["feature_name"].astype(str).to_numpy()
    gene_tokens = pd.read_csv(paths["gene_tokens"], keep_default_na=False)
    vocabulary = json.loads(checkpoint_paths["vocab.json"].read_text())
    _lupus_verify(
        len(set(genes)) == len(genes)
        and np.array_equal(genes, gene_tokens["feature_name"].to_numpy())
        and np.array_equal(gene_tokens["input_column"].to_numpy(), np.arange(len(genes)))
        and np.array_equal(gene_tokens["token_id"].to_numpy(), [vocabulary.get(gene, -1) for gene in genes]),
        "Raw genes and vocabulary differ from historical model input",
    )

    x = sp.csr_matrix(adata.X, dtype=np.float32, copy=False)
    if not x.has_canonical_format:
        x = x.copy()
        x.sum_duplicates()
        x.sort_indices()
    count_hash = hashlib.sha256(str(x.shape).encode())
    for array in (x.indptr, x.indices, x.data):
        count_hash.update(str(array.dtype).encode())
        count_hash.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    _lupus_verify(
        count_hash.hexdigest() == identity["raw_model_input_sha256"],
        "Raw counts differ from historical scGPT model input",
    )
    adata.X = x

    donors = _lupus_read_csv(paths["donors"])
    expected_split_counts = {
        "source_train": 32,
        "source_val": 8,
        "source_test": 8,
        "target_query": 20,
        "target_support_pool": 28,
    }
    _lupus_verify(
        donors["donor_id"].is_unique and donors["split"].value_counts().to_dict() == expected_split_counts,
        "Unexpected donor split sizes or duplicate donor IDs",
    )
    donor_index = donors.set_index("donor_id")
    obs_ids = obs["donor_id"].astype(str).to_numpy()
    _lupus_verify(set(obs_ids) == set(donor_index.index), "H5AD and saved donor IDs differ")
    donor_per_cell = donor_index.loc[obs_ids]
    populations = obs["population"].astype(str).map({"European American": "European", "Asian": "Asian"})
    labels = obs["disease"].astype(str).map({"normal": 0, "SLE": 1})
    population_from_split = np.where(donors["split"].str.startswith("source_"), "European", "Asian")
    _lupus_verify(
        np.array_equal(populations.to_numpy(), donor_per_cell["population"].to_numpy())
        and np.array_equal(labels.to_numpy(), donor_per_cell["y"].to_numpy())
        and np.array_equal(cell_rows["split"].to_numpy(), donor_per_cell["split"].to_numpy())
        and np.array_equal(donors["population"].to_numpy(), population_from_split),
        "Donor labels, population or split membership differ from original cells",
    )
    counts = pd.Series(obs_ids).value_counts().reindex(donor_index.index)
    expected_cases = {
        "source_train": 18,
        "source_val": 4,
        "source_test": 4,
        "target_query": 10,
        "target_support_pool": 16,
    }
    _lupus_verify(
        np.array_equal(counts.to_numpy(), donors["n_cells"].to_numpy())
        and donors.groupby("split")["y"].sum().to_dict() == expected_cases,
        "Original per-donor cell counts or diagnosis balance changed",
    )

    draws = {
        int(seed): [str(donor) for donor in draw]
        for seed, draw in json.loads(paths["draws"].read_text()).items()
    }
    support_pool = sorted(donors.loc[donors["split"].eq("target_support_pool"), "donor_id"])
    _lupus_verify(
        set(draws) == {0, 1, 2}
        and all(
            draw == np.random.default_rng(seed).permutation(support_pool).tolist()
            for seed, draw in draws.items()
        ),
        "Support draws differ from the original nested support-pool permutations",
    )

    reference = _lupus_read_csv(paths["predictions"])
    reference = reference.loc[reference["method"].eq("scGPT+LR")].reset_index(drop=True)
    settings_columns = ["support_donors_requested", "support_seed"]
    settings = {(0, -1), *((k, seed) for seed in draws for k in (1, 5, 20))}
    _lupus_verify(
        set(reference.groupby(settings_columns).groups) == settings,
        "Historical scGPT predictions do not cover all support settings",
    )
    for (k, seed), group in reference.groupby(settings_columns, sort=True):
        _lupus_verify(
            group["donor_id"].is_unique and set(group["donor_id"]) == set(donor_index.index),
            f"Historical prediction donor coverage differs at k={k}, seed={seed}",
        )
        donor_records = donor_index.loc[group["donor_id"]]
        probabilities = group["p_SLE"].to_numpy()
        fit = donor_records["split"].eq("source_train").to_numpy(copy=True)
        if k:
            fit |= group["donor_id"].isin(draws[seed][:k]).to_numpy()
        _lupus_verify(
            np.array_equal(group["y_true"].to_numpy(), donor_records["y"].to_numpy())
            and np.array_equal(group["split"].to_numpy(), donor_records["split"].to_numpy())
            and np.array_equal(group["n_cells"].to_numpy(), donor_records["n_cells"].to_numpy())
            and np.array_equal(group["population"].to_numpy(), donor_records["population"].to_numpy())
            and np.array_equal(group["used_in_fit"].to_numpy(), fit)
            and np.isfinite(probabilities).all()
            and np.all((0 <= probabilities) & (probabilities <= 1))
            and np.array_equal(group["y_pred"].to_numpy(), probabilities >= 0.5),
            f"Invalid historical scGPT predictions at k={k}, seed={seed}",
        )

    provenance = {
        "baseline_dir": str(baseline_dir),
        "checkpoint_dir": str(model_dir),
        "model_files_sha256": model_hashes,
        "raw_model_input_sha256": count_hash.hexdigest(),
        "cell_order_sha256": preparation["ordered_soma_joinid_sha256"],
        "shape": list(adata.shape),
        "donor_splits_sha256": _lupus_file_sha256(paths["donors"]),
        "support_draws_sha256": _lupus_file_sha256(paths["draws"]),
        "historical_predictions_sha256": _lupus_file_sha256(paths["predictions"]),
        "baseline_support_budgets": baseline_config["support_budgets_total_donors"],
        "split_counts": expected_split_counts,
    }
    return {
        "adata": adata,
        "donors": donors,
        "draws": draws,
        "reference": reference,
        "provenance": provenance,
    }


def build_tokens(adata, vocab, cfg, seq_len):
    """Build fixed tokens from raw positive counts using scGPT's per-cell bins."""
    from scgpt.preprocess import binning

    if seq_len < 2 or "soma_joinid" not in adata.obs:
        raise ValueError("Tokenization requires a capacity of at least two and stable cell IDs.")
    symbols = (
        adata.var.feature_name.astype(str).to_numpy()
        if "feature_name" in adata.var
        else adata.var_names.astype(str).to_numpy()
    )
    if len(set(symbols)) != len(symbols) or adata.obs.soma_joinid.duplicated().any():
        raise ValueError("Cell IDs and gene symbols must be unique.")
    known = vocab.get_stoi()
    keep = np.array([symbol in known for symbol in symbols], dtype=bool)
    gene_ids = np.asarray([known[symbol] for symbol in symbols[keep]], dtype=np.int32)
    counts = sp.csr_matrix(adata.X, dtype=np.float32)[:, keep]
    counts.sum_duplicates()
    counts.sort_indices()
    counts.eliminate_zeros()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Expected finite nonnegative raw expression counts.")
    if not np.allclose(counts.data, np.rint(counts.data), atol=1e-5, rtol=0):
        raise ValueError("Expected integer raw expression counts.")
    token_genes = np.full((adata.n_obs, seq_len), vocab[cfg["pad_token"]], dtype=np.int32)
    token_values = np.full((adata.n_obs, seq_len), cfg["pad_value"], dtype=np.float32)
    token_genes[:, 0] = vocab["<cls>"]
    previous_state = np.random.get_state()
    try:
        for row, cell_id in enumerate(adata.obs.soma_joinid):
            start, end = counts.indptr[row : row + 2]
            if end == start:
                raise ValueError(f"Cell {cell_id} has no expressed checkpoint genes.")
            seed = zlib.crc32(f"lupus-scgpt-2026:{cell_id}".encode())
            np.random.seed(seed)
            binned = binning(counts.data[start:end], n_bins=int(cfg.get("n_bins", 51)))
            genes = gene_ids[counts.indices[start:end]]
            if len(genes) >= seq_len:
                order = np.random.default_rng(seed).permutation(len(genes))[: seq_len - 1]
                genes, binned = genes[order], binned[order]
            token_genes[row, 1 : len(genes) + 1] = genes
            token_values[row, 1 : len(genes) + 1] = binned
    finally:
        np.random.set_state(previous_state)
    return torch.from_numpy(token_genes), torch.from_numpy(token_values)


class _LupusLoRA(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        if not 1 <= rank <= min(weight.shape):
            raise ValueError("LoRA rank must fit the target weight matrix.")
        self.down = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.up = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.scale = 2.0  # alpha = 2 * rank

    def forward(self, weight):
        return weight + (self.up @ self.down).to(weight.dtype) * self.scale


class _LupusDonorModel(nn.Module):
    def __init__(self, backbone, cfg_run, device):
        super().__init__()
        self.device = torch.device(device)
        self.backbone = backbone.to(self.device)
        self.backbone.requires_grad_(False)
        self.head = nn.Linear(backbone.d_model, 1).to(self.device)
        self.method = cfg_run["method"]
        self.eval_cells = cfg_run.get("eval_cells")
        self.cell_batch_size = int(cfg_run.get("cell_batch_size", 8))
        self.donor_batch_size = int(cfg_run.get("donor_batch_size", 4))
        if min(self.cell_batch_size, self.donor_batch_size) < 1:
            raise ValueError("Cell and donor batch sizes must be positive.")
        self.pad_id = backbone.encoder.embedding.padding_idx
        self.frozen_cache = cfg_run.get("frozen_cache", {})
        self.amp_dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
            if self.device.type == "cuda"
            else None
        )
        # The nested and fused Transformer paths access the original weights directly.
        torch.backends.mha.set_fastpath_enabled(False)
        backbone.transformer_encoder.use_nested_tensor = False
        layers = backbone.transformer_encoder.layers
        if self.method == "lora":
            layer_count = int(cfg_run.get("lora_layers", 2))
            if not 1 <= layer_count <= len(layers):
                raise ValueError("Invalid count of LoRA-equipped transformer blocks.")
            for layer in layers[-layer_count:]:
                # Standard PyTorch attention packs Q, K and V into a single weight.
                for module, name in (
                    (layer.self_attn, "in_proj_weight"),
                    (layer.self_attn.out_proj, "weight"),
                ):
                    weight = getattr(module, name)
                    parametrize.register_parametrization(
                        module, name, _LupusLoRA(weight, int(cfg_run["rank"]))
                    )
        elif self.method == "last_block":
            layers[-1].requires_grad_(True)
        elif self.method != "frozen":
            raise ValueError(f"Unknown scGPT fine-tuning method {self.method!r}.")
        self.backbone.eval()

    def cell_embeddings(self, tokens, rows):
        genes = tokens[0][rows].to(self.device, dtype=torch.long)
        values = tokens[1][rows].to(self.device)
        amp = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()
        with amp:
            encoded = self.backbone._encode(genes, values, src_key_padding_mask=genes.eq(self.pad_id))
        return F.normalize(encoded[:, 0, :].float(), dim=-1)

    def pooled_embeddings(self, tokens, donor_rows):
        sizes = [len(rows) for rows in donor_rows]
        if min(sizes) < 1:
            raise ValueError("Every donor needs at least one cell.")
        flat = np.concatenate(donor_rows)
        if self.method == "frozen":
            missing = np.unique([row for row in flat if int(row) not in self.frozen_cache])
            for start in range(0, len(missing), max(32, self.cell_batch_size)):
                rows = missing[start : start + max(32, self.cell_batch_size)].astype(np.int64)
                with torch.no_grad():
                    vectors = self.cell_embeddings(tokens, rows).cpu()
                self.frozen_cache.update(zip(map(int, rows), vectors.unbind(0)))
            embeddings = torch.stack([self.frozen_cache[int(row)] for row in flat]).to(self.device)
        else:
            embeddings = torch.cat(
                [
                    self.cell_embeddings(tokens, flat[start : start + self.cell_batch_size])
                    for start in range(0, len(flat), self.cell_batch_size)
                ]
            )
        return torch.stack([section.mean(0) for section in embeddings.split(sizes)])

    def donor_logits(self, tokens, donor_rows):
        return self.head(self.pooled_embeddings(tokens, donor_rows)).squeeze(-1)


def _sample_lupus_bag(rows, donor, cap, run_seed=None, epoch=None):
    rows = np.asarray(rows, dtype=np.int64)
    if cap is None or cap >= len(rows):
        return rows
    if cap < 1:
        raise ValueError("Cell cap must be positive.")
    key = [20261130, int(donor)] if run_seed is None else [20261130, int(donor), int(run_seed), int(epoch)]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    return np.sort(rng.permutation(rows)[:cap])


@torch.no_grad()
def predict_donors(runner, tokens, bags, ids, device, eval_cells=None):
    """Return donor SLE probabilities in the same order as ids."""
    if torch.device(device).type != runner.device.type:
        raise ValueError("Prediction device must match the training device.")
    runner.eval()
    cap = runner.eval_cells if eval_cells is None else eval_cells
    donor_rows = [_sample_lupus_bag(bags[index], index, cap) for index in ids]
    result = []
    for start in range(0, len(donor_rows), runner.donor_batch_size):
        logits = runner.donor_logits(tokens, donor_rows[start : start + runner.donor_batch_size])
        result.extend(logits.sigmoid().cpu().tolist())
    probabilities = np.asarray(result, dtype=float)
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Nonfinite donor SLE probabilities.")
    return probabilities
