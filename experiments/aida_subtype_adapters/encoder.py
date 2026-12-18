"""scGPT tokenization and last-two-block adapters for AIDA subtype annotation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from embed_missing_scgpt import _load_model, _vocab_and_args
from scipy import sparse
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, Dataset, SequentialSampler

CHECKPOINT_SHA256 = {
    "best_model.pt": "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
    "args.json": "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    "vocab.json": "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
}


class _CellRows(Dataset):
    def __init__(self, counts, gene_ids, cls_id, pad_value):
        self.counts = counts
        self.gene_ids = gene_ids
        self.cls_id = cls_id
        self.pad_value = pad_value

    def __len__(self):
        return self.counts.shape[0]

    def __getitem__(self, index):
        start, stop = self.counts.indptr[index : index + 2]
        columns = self.counts.indices[start:stop]
        values = self.counts.data[start:stop]
        # The official dense dataset uses np.nonzero in ascending gene order.
        expressed = values != 0
        return {
            "id": index,
            "genes": torch.from_numpy(np.insert(self.gene_ids[columns[expressed]], 0, self.cls_id)),
            "expressions": torch.from_numpy(np.insert(values[expressed], 0, self.pad_value)),
        }


def _indices(values, size, label):
    indices = np.arange(size) if values is None else np.asarray(values)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not indices.size
        or len(np.unique(indices)) != len(indices)
        or indices.min() < 0
        or indices.max() >= size
    ):
        raise ValueError(f"{label} must be unique integer indices in range.")
    return indices


def _count_chunk(matrix, source_rows, model_columns):
    if np.all(np.diff(source_rows) == 1):
        ordered = matrix[int(source_rows[0]) : int(source_rows[-1]) + 1, :]
    else:
        physical_order = np.argsort(source_rows)
        ordered = sparse.csr_matrix(matrix[source_rows[physical_order], :])[
            physical_order.argsort()
        ]
    counts = sparse.csr_matrix(ordered, dtype=np.float32)
    if model_columns is not None:
        counts = counts[:, model_columns]
    if not counts.has_canonical_format:
        counts.sum_duplicates()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Expected finite nonnegative raw expression counts.")
    return counts


def tokenize(
    adata,
    model_dir,
    *,
    rows=None,
    source_order=None,
    column_order=None,
    batch_size=128,
    chunk=10_000,
    max_length=1200,
    seed=0,
    workers=12,
):
    """Tokenize once on the CPU and return aligned gene and expression tensors.

    The official collator bins counts and randomly caps each cell at 1,200
    tokens. Passing a full original source scope and `rows` collates every
    original batch before selecting rows, so the RNG context is preserved when
    the original worker count and versions are available. For B4's extra-cell
    scope, the original helper used batches of 64 and chunks of 2,000.

    For a backed input, `source_order` and `column_order` describe the original
    logical order of physical H5AD rows and columns. Only one count chunk is
    materialized at a time. `rows` selects outputs in the logical row order.
    """
    from scgpt.data_collator import DataCollator

    if not adata.n_obs or min(batch_size, chunk) < 1 or max_length < 2:
        raise ValueError(
            "Tokenization requires cells, positive batch sizes and room for expression tokens."
        )
    if workers < 0:
        raise ValueError("Worker count must be nonnegative.")
    if adata.isbacked and adata.is_view:
        raise ValueError(
            "Open the full backed count file and use source_order and column_order to reorder it."
        )

    vocab, config = _vocab_and_args(Path(model_dir))
    symbols = adata.var.feature_name if "feature_name" in adata.var else adata.var_names
    source_columns = _indices(column_order, adata.n_vars, "Source gene positions")
    symbols = np.asarray(symbols, dtype=str)[source_columns]
    vocabulary = vocab.get_stoi()
    keep = np.fromiter((symbol in vocabulary for symbol in symbols), bool, len(symbols))
    if not np.any(keep) or len(np.unique(symbols[keep])) != int(keep.sum()):
        raise ValueError("Expected unique gene symbols that match the scGPT vocabulary.")
    gene_ids = np.asarray([vocabulary[symbol] for symbol in symbols[keep]], dtype=np.int64)
    model_columns = None if column_order is None and keep.all() else source_columns[keep]
    source_rows = _indices(source_order, adata.n_obs, "Source cell positions")
    chosen = _indices(rows, len(source_rows), "Token output positions")
    matrix = adata.X
    destination = np.full(len(source_rows), -1, dtype=np.int64)
    destination[chosen] = np.arange(len(chosen))

    pad_id = vocab[config["pad_token"]]
    pad_value = config["pad_value"]
    collator = DataCollator(
        do_padding=True,
        pad_token_id=pad_id,
        pad_value=pad_value,
        do_mlm=False,
        do_binning=True,
        max_length=max_length,
        sampling=True,
        keep_first_n_tokens=1,
    )
    genes = torch.full((len(chosen), max_length), pad_id, dtype=torch.int32)
    expressions = torch.full((len(chosen), max_length), pad_value, dtype=torch.float32)
    final_chunk = int(chosen.max()) // chunk
    replay_end = min((final_chunk + 1) * chunk, len(source_rows))
    numpy_state = np.random.get_state()
    try:
        np.random.seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for start in range(0, replay_end, chunk):
                stop = min(start + chunk, len(source_rows))
                counts = _count_chunk(matrix, source_rows[start:stop], model_columns)
                dataset = _CellRows(counts, gene_ids, vocab["<cls>"], pad_value)
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    sampler=SequentialSampler(dataset),
                    collate_fn=collator,
                    num_workers=workers,
                    pin_memory=torch.cuda.is_available(),
                    drop_last=False,
                )
                offset = start
                for batch in loader:
                    batch_genes, batch_values = batch["gene"], batch["expr"]
                    size, width = batch_genes.shape
                    target = destination[offset : offset + size]
                    selected = np.flatnonzero(target >= 0)
                    if selected.size:
                        genes[target[selected], :width] = batch_genes[selected].to(torch.int32)
                        expressions[target[selected], :width] = batch_values[selected]
                    offset += size
                if offset != stop:
                    raise ValueError("Tokenization did not produce all rows in the source chunk.")
                if (start // chunk + 1) % 5 == 0 or stop == replay_end:
                    print(f"Tokenized {stop:,}/{replay_end:,} source cells", flush=True)
    finally:
        np.random.set_state(numpy_state)
    return genes, expressions


def load_encoder(model_dir, device):
    """Load the verified pretrained scGPT model shared by all arms."""
    model_dir = Path(model_dir)
    for name, expected in CHECKPOINT_SHA256.items():
        with (model_dir / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected pretrained scGPT file: {name}")
    vocab, config = _vocab_and_args(model_dir)
    model = _load_model(model_dir, vocab, config, device)
    _use_standard_attention(model)
    return model


def _use_standard_attention(model):
    # Fused inference paths can skip access to parametrized projections.
    torch.backends.mha.set_fastpath_enabled(False)
    model.transformer_encoder.use_nested_tensor = False


class _FeedForwardLoRA(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        if not 1 <= rank <= min(weight.shape):
            raise ValueError("LoRA rank must fit the feed-forward matrix.")
        self.down = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.up = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, weight):
        return weight + 2 * (self.up @ self.down).to(weight.dtype)


class _QueryValueLoRA(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        width = weight.shape[1]
        if weight.shape != (3 * width, width) or not 1 <= rank <= width:
            raise ValueError("Expected packed query/key/value weights and a valid LoRA rank.")
        self.down = nn.Parameter(weight.new_empty(2, rank, width))
        self.up = nn.Parameter(weight.new_zeros(2, width, rank))
        for matrix in self.down.unbind():
            nn.init.kaiming_uniform_(matrix, a=math.sqrt(5))

    def forward(self, weight):
        query, key, value = weight.chunk(3, dim=0)
        query_delta, value_delta = (self.up @ self.down).to(weight.dtype).unbind()
        return torch.cat((query + 2 * query_delta, key, value + 2 * value_delta), dim=0)


def configure_adapter(model, method, rank=8, depth=2):
    """Expose only the requested adaptation weights in the final blocks."""
    if method not in {"qv_lora", "ffn_lora", "layernorm"}:
        raise ValueError(f"Unknown scGPT adaptation method: {method}")
    layers = model.transformer_encoder.layers
    if not 1 <= depth <= len(layers):
        raise ValueError("Adaptation depth must fit the encoder.")
    model.requires_grad_(False)
    model.eval()
    _use_standard_attention(model)
    for layer in layers[-depth:]:
        if method == "qv_lora":
            projection = layer.self_attn
            parametrize.register_parametrization(
                projection, "in_proj_weight", _QueryValueLoRA(projection.in_proj_weight, rank)
            )
        elif method == "ffn_lora":
            for projection in (layer.linear1, layer.linear2):
                parametrize.register_parametrization(
                    projection, "weight", _FeedForwardLoRA(projection.weight, rank)
                )
        else:
            layer.norm1.requires_grad_(True)
            layer.norm2.requires_grad_(True)
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def encode_batch(model, genes, expressions, *, amp_dtype=torch.float16):
    """Compute normalized CLS embeddings with the original CUDA precision."""
    device = next(model.parameters()).device
    genes = genes.to(device, dtype=torch.long)
    expressions = expressions.to(device, dtype=torch.float32)
    pad_id = model.encoder.embedding.padding_idx
    with torch.autocast(
        device.type, dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None
    ):
        encoded = model._encode(genes, expressions, src_key_padding_mask=genes.eq(pad_id))
    return F.normalize(encoded[:, 0, :].float(), dim=-1)
