"""Test the source-only lupus FFN adapter on the two COVID cartridges.

Run notebooks/covid_cell_annotation.ipynb through section 7 with QUICK and
TRIAL disabled. Set lupus_output to the OUTPUT directory printed by
lupus_classification.ipynb. Run this cell with the repository on sys.path.

    from experiments.lupus_to_covid.transfer import encode_pair, evaluate

    adapter_path = Path(lupus_output) / "k0_draw-1" / "lora_ffn.pt"
    features = encode_pair(COV, COV_X, COV_GID, MODEL_DIR, adapter_path,
                           load_scgpt, encode_cls, DEVICE)
    runs, summary = evaluate(features, COV_Y, COV_BATCH, budget_split, fit_linear_probe)
    runs.to_csv("per_run.csv", index=False)
    summary.to_csv("summary.csv", index=False)

The T4 run uses CUDA throughout. For the M5 replication, set the notebook's
DEVICE to "mps" before encoding and "cpu" before fitting the probes. Set
archived_only=True in encode_pair to require the original epoch-2 weights.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

EXPECTED_COHORT = "8916728918cb43766bc09fc57804418cf72059fcb4406981769c8d4c23e1be6e"
EXPECTED_SPLITS = "6604bf901dea3960e7ab369a66eccdda4de63862bdd4cf7486c7223f0ac8ee63"
_LUPUS_BASE_HASHES = {
    "best_model.pt": "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
    "args.json": "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    "vocab.json": "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
}
_LUPUS_FFN_HASH = "65191ee8ba6a337a8509927cc89f1422d6bff4edafd759af4282f4fb55089c9b"
_COVID_CLASSES = ("CD4 T", "CD8 T", "NK", "B", "CD14 Mono")
_COVID_FOLDS = (("B3", "B7"), ("B7", "B3"))
_COVID_BUDGETS = (10, 50, 200, "all")
_TRANSFER_ARMS = ("Pretrained frozen scGPT", "Lupus FFN LoRA frozen scGPT")


def _transfer_sha256(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _load_verified_lupus_adapter(model_dir, adapter_path, archived_only):
    import torch

    if {name: _transfer_sha256(model_dir / name) for name in _LUPUS_BASE_HASHES} != _LUPUS_BASE_HASHES:
        raise ValueError("The scGPT model files differ from the original verified Lupus base bundle.")
    adapter_path = Path(adapter_path)
    checksum = _transfer_sha256(adapter_path)
    if archived_only and checksum != _LUPUS_FFN_HASH:
        raise ValueError("The adapter differs from the archived source-only epoch-2 lupus checkpoint.")
    archive = torch.load(adapter_path, map_location="cpu", weights_only=True)
    config = archive["config"]
    expected = {
        "method": "lora_ffn",
        "rank": 8,
        "depth": 2,
        "epochs": 3,
        "encoder_lr": 0.0001,
        "seed": 123,
        "eval_cells": 24,
        "class_weights": [32 / (2 * 14), 32 / (2 * 18)],
    }
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError("Source-only lupus FFN adapter settings differ.")
    if checksum != _LUPUS_FFN_HASH:
        # A fresh fit must match the zero-support record produced alongside its weights.
        record = json.loads(adapter_path.with_suffix(".json").read_text())
        if (
            record["weights_sha256"] != checksum
            or record["config"] != config
            or record["budget"] != 0
            or record["draw"] != -1
            or record["support_ids"] != []
        ):
            raise ValueError("Expected the matching zero-support lupus run.")
    return archive["parameters"]


def _lupus_ffn_deltas(model, parameters):
    import torch

    targets = [
        f"transformer_encoder.layers.{layer}.{projection}"
        for layer in (10, 11)
        for projection in ("linear1", "linear2")
    ]
    expected_keys = {
        f"{target}.parametrizations.weight.0.{side}" for target in targets for side in ("up", "down")
    }
    if set(parameters) != expected_keys:
        raise ValueError("Expected eight final-two-block FFN low-rank factors.")
    deltas = []
    for target in targets:
        weight = model.get_submodule(target).weight
        stem = f"{target}.parametrizations.weight.0"
        up, down = parameters[f"{stem}.up"], parameters[f"{stem}.down"]
        if (
            up.shape != (weight.shape[0], 8)
            or down.shape != (8, weight.shape[1])
            or not torch.isfinite(up).all()
            or not torch.isfinite(down).all()
        ):
            raise ValueError(f"Invalid FFN factors for {target}.")
        delta = (2 * (up.float() @ down.float())).to(weight)
        if not torch.isfinite(delta).all() or not torch.any(delta):
            raise ValueError(f"Nonfinite or zero saved encoder update for {target}.")
        deltas.append((weight, delta))
    return deltas


def encode_pair(
    cohort, counts, token_ids, model_dir, adapter_path, load_scgpt, encode_cls, device, *, archived_only=False
):
    """Encode the benchmark cells twice, changing only the final two FFN blocks."""
    import torch

    labels = cohort.obs.label.astype(str).to_numpy()
    batches = cohort.obs.batch.astype(str).to_numpy()
    fingerprint = hashlib.sha256()
    fingerprint.update(
        json.dumps(
            list(zip(cohort.obs_names.astype(str), labels, batches, strict=True)),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    fingerprint.update(np.asarray(counts.shape, dtype="<i8").tobytes())
    for array, kind in (
        (token_ids, "<i8"),
        (counts.indptr, "<i8"),
        (counts.indices, "<i8"),
        (counts.data, "<f4"),
    ):
        fingerprint.update(memoryview(np.ascontiguousarray(array, dtype=kind)).cast("B"))

    if fingerprint.hexdigest() != EXPECTED_COHORT:
        raise ValueError("COVID cell order, labels, gene tokens or counts differ from the transfer study.")
    params = _load_verified_lupus_adapter(Path(model_dir), adapter_path, archived_only)
    model = load_scgpt(model_dir=model_dir, device=device)[0]
    model.eval().requires_grad_(False)

    def encode():
        # The tokenizer uses NumPy to break ties between expression bins.
        np.random.seed(0)
        torch.manual_seed(0)
        return encode_cls(model, counts, token_ids, np.arange(len(labels)))

    frozen = encode()
    with torch.no_grad():
        for weight, delta in _lupus_ffn_deltas(model, params):
            weight.add_(delta)
    adapted = encode()
    if frozen.shape != (len(labels), 512) or adapted.shape != frozen.shape or np.array_equal(frozen, adapted):
        raise ValueError("Expected aligned embeddings and a nonzero encoder change.")
    return frozen, adapted


def evaluate(embeddings, labels, batches, budget_split, fit_linear_probe):
    """Fit each pair on identical support cells and score the opposite cartridge."""
    labels, batches = np.asarray(labels), np.asarray(batches)
    if len(embeddings) != 2 or any(len(x) != len(labels) or not np.isfinite(x).all() for x in embeddings):
        raise ValueError("Both embedding matrices must be finite and match the COVID cell order.")
    rows = []
    ordered = hashlib.sha256()
    for train, test in _COVID_FOLDS:
        train_rows = np.flatnonzero(batches == train)
        test_rows = np.flatnonzero(batches == test)
        for budget in _COVID_BUDGETS:
            for draw in range(1 if budget == "all" else 3):
                support, validation = budget_split(train_rows, labels, budget, draw)
                if np.intersect1d(support, validation).size or not np.all(
                    batches[np.r_[support, validation]] == train
                ):
                    raise ValueError("Support, validation and test sets must be disjoint.")
                for group in (support, validation, test_rows):
                    ordered.update(np.asarray(group, dtype="<i8").tobytes())
                for arm, x in zip(_TRANSFER_ARMS, embeddings, strict=True):
                    model = fit_linear_probe(x[support], labels[support], x[validation], labels[validation])
                    row = {
                        "train": train,
                        "test": test,
                        "budget": str(budget),
                        "draw": draw,
                        "method": arm,
                        "n_support": len(support),
                        "n_validation": len(validation),
                        "n_test": len(test_rows),
                        "selected_l2": float(model.l2),
                    }
                    for scope, index in (("validation", validation), ("test", test_rows)):
                        pred = model(x[index]).argmax(1)
                        scores = f1_score(
                            labels[index],
                            pred,
                            labels=np.arange(len(_COVID_CLASSES)),
                            average=None,
                            zero_division=0,
                        )
                        row[f"{scope}_macro_f1"] = scores.mean()
                        row.update(
                            {
                                f"{scope}_f1_{name}": score
                                for name, score in zip(_COVID_CLASSES, scores, strict=True)
                            }
                        )
                    rows.append(row)
    if ordered.hexdigest() != EXPECTED_SPLITS:
        raise ValueError("The 20 support and validation draws differ from the transfer study.")
    runs = pd.DataFrame(rows)
    return runs, summarize(runs)


def summarize(rows):
    """Compare paired scores by budget. The ranges span draws and cartridge directions."""
    keys = ["train", "test", "budget", "draw"]
    metrics = ["validation_macro_f1", "test_macro_f1"]
    original = rows.loc[rows.method.eq(_TRANSFER_ARMS[0])].set_index(keys)
    adapted = rows.loc[rows.method.eq(_TRANSFER_ARMS[1])].set_index(keys)
    if (
        not original.index.is_unique
        or not adapted.index.is_unique
        or not original.index.equals(adapted.index)
    ):
        raise ValueError("The paired results do not use identical settings.")
    paired = (adapted[metrics] - original[metrics]).add_prefix("delta_").reset_index()

    ordering = [str(value) for value in _COVID_BUDGETS]
    summary = []
    for budget in ordering:
        cohort = rows.loc[rows.budget.eq(budget)]
        delta = paired.loc[paired.budget.eq(budget)]
        summary.append(
            {
                "budget": budget,
                "paired_settings": len(delta),
                **{
                    f"{prefix}_{metric}": float(cohort.loc[cohort.method.eq(arm), metric].mean())
                    for prefix, arm in zip(("pretrained", "lupus_ffn"), _TRANSFER_ARMS, strict=True)
                    for metric in ("validation_macro_f1", "test_macro_f1")
                },
                **{
                    f"{scope}_delta_{stat}": float(getattr(delta[f"delta_{scope}_macro_f1"], stat)())
                    for scope in ("validation", "test")
                    for stat in ("mean", "min", "max")
                },
            }
        )
    return pd.DataFrame(summary)
