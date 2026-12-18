"""Paired cell-level adaptation on fixed AIDA subtype cohorts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fine_label_scgpt_diagnostic import _fit_probe, _scores
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .data import task_tokens
from .encoder import CHECKPOINT_SHA256, configure_adapter, encode_batch, load_encoder
from .report import SETTINGS, write_results

PARAMETERS = {"ffn_lora": 32768, "qv_lora": 32768, "layernorm": 4096}
SEED = 123
EPOCHS = 3
LR = 1e-4


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def save_result(path, result, replay):
    """Replay must reproduce the original scores without replacing them."""
    if replay:
        if json.loads(path.read_text()) != result:
            raise ValueError(f"Checkpoint replay differs from {path}")
    else:
        save_json(path, result)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def fit_probe(features, task, fit, device):
    predict, diagnostics, (head, mean, scale) = _fit_probe(
        features[fit],
        task.y[fit],
        features[task.source_val],
        task.y[task.source_val],
        task.class_weights,
        device=device,
        return_model=True,
    )
    head.requires_grad_(False)
    return (
        predict,
        diagnostics,
        head,
        torch.tensor(mean, device=device),
        torch.tensor(scale, device=device),
    )


def metric_record(task, rows, probabilities):
    truth = task.y[rows]
    prediction = probabilities.argmax(1)
    scores, (precision, recall, f1, support) = _scores(truth, prediction, len(task.labels))
    classes = [
        {
            "label": label,
            "f1": float(f1[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "query_cells": int(support[i]),
        }
        for i, label in enumerate(task.labels)
    ]
    return scores, classes


def query_metrics(task, probabilities):
    """Compute pooled metrics and private donor scores in consistent donor order."""
    scores, classes = metric_record(task, task.query, probabilities)
    donors, group = np.unique(task.obs.loc[task.query, "donor_id"], return_inverse=True)
    k = len(task.labels)
    counts = np.zeros((len(donors), k, k), dtype=np.int64)
    np.add.at(counts, (group, task.y[task.query], probabilities.argmax(1)), 1)
    truth, called = counts.sum(axis=2), counts.sum(axis=1)
    # Include only classes present in each donor's true labels.
    f1 = 2 * counts.diagonal(axis1=1, axis2=2) / np.maximum(truth + called, 1)
    donor_f1 = f1.mean(axis=1, where=truth > 0)
    return {**scores, "classes": classes, "donor_f1": donor_f1.tolist()}


def replay_archived(task, device):
    """Re-fit original L2 on archived features and compare measured draw scores."""
    records = []
    historical = task.historical.set_index(["support_donors_requested", "support_seed"])
    for budget, draw in SETTINGS:
        fit = task.fit_mask(budget, draw)
        predict, *_ = fit_probe(task.embeddings, task, fit, device)
        scores, _ = metric_record(task, task.query, predict(task.embeddings[task.query]))
        old = (
            historical.loc[(budget, draw), "macro_f1"]
            if (budget, draw) in historical.index
            else None
        )
        records.append(
            {
                "budget": budget,
                "draw": draw,
                **scores,
                "historical_macro_f1": None if old is None else float(old),
            }
        )
    worst = max(
        (
            abs(row["macro_f1"] - row["historical_macro_f1"])
            for row in records
            if row["historical_macro_f1"] is not None
        ),
        default=0,
    )
    print(f"  Largest cached L2 replay difference: {100 * worst:.3f} macro-F1 points", flush=True)
    return records


def iter_features(model, tokens, rows, batch_size):
    genes, values = tokens
    for start in range(0, len(rows), batch_size):
        indices = rows[start : start + batch_size]
        gene = genes[indices]
        value = values[indices]
        # Remove only right padding that every row in this batch shares.
        width = int(gene.ne(model.encoder.embedding.padding_idx).sum(1).max())
        yield indices, encode_batch(model, gene[:, :width], value[:, :width])


@torch.no_grad()
def embed_rows(model, tokens, rows, batch_size):
    return np.concatenate(
        [
            features.float().cpu().numpy()
            for _, features in iter_features(model, tokens, rows, batch_size)
        ]
    )


def validation_record(task, predict, features, epoch, train_loss):
    probabilities = predict(features)
    truth = task.y[task.source_val]
    score = _scores(truth, probabilities.argmax(1), len(task.labels))[0]["macro_f1"]
    # Average one-vs-rest AUROC over the classes observed on the source validation set.
    roc = np.mean([roc_auc_score(truth == i, probabilities[:, i]) for i in np.unique(truth)])
    loss = -np.log(probabilities[np.arange(len(truth)), truth].clip(1e-12)).mean()
    return {
        "epoch": epoch,
        "validation_macro_f1": score,
        "validation_auroc_ovr": float(roc),
        "validation_loss": float(loss),
        "train_loss": train_loss,
    }


def select_key(record):
    return (
        record["validation_macro_f1"],
        record["validation_auroc_ovr"],
        -record["validation_loss"],
        -record["epoch"],
    )


def fit_adapter(
    task, tokens, fit, frozen, fitted, method, output_dir, signature, batch_size, device, replay
):
    predict, _, head, mean, scale = fitted
    torch.manual_seed(SEED)
    encoder = load_encoder(task.model_dir, device)
    configure_adapter(encoder, method)
    learned = {name: p for name, p in encoder.named_parameters() if p.requires_grad}
    if sum(p.numel() for p in learned.values()) != PARAMETERS[method] or any(
        p.requires_grad for p in head.parameters()
    ):
        raise ValueError(f"Incorrect trainable parameters for {method}.")
    optimizer = torch.optim.AdamW(learned.values(), lr=LR, weight_decay=0.0)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=torch.device(device).type == "cuda")
    class_weights = torch.tensor(task.class_weights, dtype=torch.float32, device=device)
    labels = torch.tensor(task.y, dtype=torch.long, device=device)
    train_rows, val_rows = np.flatnonzero(fit), np.flatnonzero(task.source_val)
    latest_path = output_dir / f"{method}.resume.pt"
    history = [validation_record(task, predict, frozen[val_rows], 0, None)]
    initial_state = {name: p.detach().cpu().clone() for name, p in learned.items()}
    best_state, trained_names = initial_state, set()
    if latest_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        if saved["signature"] != signature or saved["history"][0] != history[0]:
            raise ValueError(f"{latest_path.name} belongs to a different input or probe.")
        history, best_state, trained_names = (
            saved["history"],
            saved["best"],
            set(saved["trained_names"]),
        )
        with torch.no_grad():
            for name, param in learned.items():
                param.copy_(saved["latest"][name])
        optimizer.load_state_dict(saved["optimizer"])
        grad_scaler.load_state_dict(saved["grad_scaler"])
    if replay and len(history) != EPOCHS + 1:
        raise ValueError(f"Missing or incomplete checkpoint: {latest_path}")
    for epoch in range(len(history), EPOCHS + 1):
        order = np.random.default_rng(np.random.SeedSequence([SEED, epoch])).permutation(train_rows)
        total_loss = 0.0
        for batch, (indices, features) in enumerate(
            iter_features(encoder, tokens, order, batch_size)
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = head((features.float() - mean) / scale)
            loss = (
                F.cross_entropy(logits, labels[indices], reduction="none")
                * class_weights[labels[indices]]
            ).mean()
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(learned.values(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            total_loss += float(loss.detach()) * len(indices)
            if (batch + 1) % 200 == 0:
                print(
                    f"    {method} epoch {epoch}: {min((batch + 1) * batch_size, len(order)):,}/{len(order):,} cells",
                    flush=True,
                )
        if not np.isfinite(total_loss) or any(
            not torch.isfinite(p).all() for p in learned.values()
        ):
            raise FloatingPointError(f"Invalid {method} update in epoch {epoch}.")
        state = {name: p.detach().cpu().clone() for name, p in learned.items()}
        trained_names.update(
            name for name in learned if not torch.equal(state[name], initial_state[name])
        )
        val_features = embed_rows(encoder, tokens, val_rows, batch_size)
        record = validation_record(task, predict, val_features, epoch, total_loss / len(order))
        if select_key(record) > max(map(select_key, history)):
            best_state = state
        history.append(record)
        temporary = latest_path.with_suffix(".tmp")
        torch.save(
            {
                "signature": signature,
                "latest": state,
                "best": best_state,
                "history": history,
                "optimizer": optimizer.state_dict(),
                "grad_scaler": grad_scaler.state_dict(),
                "trained_names": sorted(trained_names),
            },
            temporary,
        )
        temporary.replace(latest_path)
        print(
            f"    {method} epoch {epoch}: source validation macro-F1 {record['validation_macro_f1']:.4f}",
            flush=True,
        )

    if not trained_names:
        raise RuntimeError(f"{method} training made no parameter updates.")
    selected_epoch = max(history, key=select_key)["epoch"]
    query_rows = np.flatnonzero(task.query)
    if selected_epoch == 0:
        query = frozen[query_rows]
    else:
        with torch.no_grad():
            for name, p in learned.items():
                p.copy_(best_state[name])
        query = embed_rows(encoder, tokens, query_rows, batch_size)
    return predict(query), {
        "selected_epoch": selected_epoch,
        "history": history,
        "trainable_encoder_parameters": PARAMETERS[method],
        "trainable_head_parameters": 0,
        "optimizer_updated_tensors": sorted(trained_names),
    }


def run_task(task, tokens, output_dir, *, replay=False, device="cuda", batch_size=16):
    """Run paired comparisons using a single common fresh token stream per task."""
    output_dir = Path(output_dir)
    if not replay:
        output_dir.mkdir(parents=True, exist_ok=True)
    task_name = task.task
    token_hash = hashlib.sha256()
    for tensor in tokens:
        array = tensor.contiguous().numpy()
        token_hash.update(str(array.shape).encode())
        token_hash.update(str(array.dtype).encode())
        token_hash.update(memoryview(array).cast("B"))
    source = Path(__file__).resolve().parent
    training_code = [source / name for name in ("data.py", "encoder.py", "run.py")]
    training_code.extend(
        source.parent / name
        for name in ("fine_label_scgpt_diagnostic.py", "embed_missing_scgpt.py")
    )
    input_identity = {
        **task.provenance,
        "tokens_sha256": token_hash.hexdigest(),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in training_code
        },
        "checkpoint": CHECKPOINT_SHA256,
        "workers": 12,
    }
    cfg = {
        "task": task_name,
        "batch_size": batch_size,
        "lr": LR,
        "seed": SEED,
        "epochs": EPOCHS,
        "device": str(device),
        "torch": torch.__version__,
        "inputs": input_identity,
    }
    if torch.device(device).type == "cuda":
        cfg["gpu"] = torch.cuda.get_device_name()
    identity = digest(cfg)
    manifest = output_dir / "run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"] != identity:
        raise ValueError(
            "Output folder belongs to a different configuration. Choose a new directory."
        )
    if replay and not manifest.exists():
        raise FileNotFoundError(f"Cannot replay missing run: {manifest}")
    if not manifest.exists():
        save_json(manifest, {"signature": identity, **cfg})
    archived = {(row["budget"], row["draw"]): row for row in replay_archived(task, device)}
    all_fit = np.stack([task.fit_mask(budget, draw) for budget, draw in SETTINGS]).any(0)
    active = np.flatnonzero(all_fit | task.source_val | task.query)
    frozen_path = output_dir / "frozen_features.npz"
    if replay or frozen_path.exists():
        with np.load(frozen_path) as data:
            if data["signature"].item() != identity or not np.array_equal(data["rows"], active):
                raise ValueError(
                    "Cached frozen embeddings do not match input identity and row order."
                )
            active_features = data["features"]
    else:
        model = load_encoder(task.model_dir, device)
        active_features = embed_rows(model, tokens, active, batch_size)
        del model
        temporary = frozen_path.with_suffix(".tmp.npz")
        np.savez(temporary, features=active_features, rows=active, signature=identity)
        temporary.replace(frozen_path)
    if (
        active_features.shape != (len(active), task.embeddings.shape[1])
        or not np.isfinite(active_features).all()
    ):
        raise ValueError("Invalid shared-input frozen embedding cache.")
    frozen = np.full_like(task.embeddings, np.nan)
    frozen[active] = active_features
    gaps, probes = [], {}
    for budget, draw in SETTINGS:
        fit = task.fit_mask(budget, draw)
        fitted = fit_probe(frozen, task, fit, device)
        probes[budget, draw] = fitted
        scores = query_metrics(task, fitted[0](frozen[task.query]))
        gaps.append(abs(scores["macro_f1"] - archived[budget, draw]["macro_f1"]))
        dest = output_dir / f"k{budget}_draw{draw}"
        if not replay:
            dest.mkdir(exist_ok=True)
        save_result(
            dest / "frozen_l2.json",
            {"task": task_name, "budget": budget, "draw": draw, "method": "frozen_l2", **scores},
            replay,
        )
    worst = max(gaps)
    print(
        f"  Largest shared-token vs. archived difference: {100 * worst:.3f} macro-F1 points",
        flush=True,
    )

    for budget, draw in SETTINGS:
        dest = output_dir / f"k{budget}_draw{draw}"
        print(f"{task_name} | {budget} support donors | draw {draw}", flush=True)
        fit = task.fit_mask(budget, draw)
        fitted = probes[budget, draw]
        for method in PARAMETERS:
            path = dest / f"{method}.json"
            arm_signature = digest([identity, budget, draw, method])
            if path.exists():
                if json.loads(path.read_text())["signature"] != arm_signature:
                    raise ValueError(f"Stored checkpoint for {path.name} has a different identity.")
                if not replay:
                    continue
            probabilities, details = fit_adapter(
                task,
                tokens,
                fit,
                frozen,
                fitted,
                method,
                dest,
                arm_signature,
                batch_size,
                device,
                replay,
            )
            scores = query_metrics(task, probabilities)
            save_result(
                path,
                {
                    "task": task_name,
                    "budget": budget,
                    "draw": draw,
                    "method": method,
                    "signature": arm_signature,
                    **scores,
                    **details,
                },
                replay,
            )
    return [json.loads(path.read_text()) for path in sorted(output_dir.glob("k*_draw*/*.json"))]


def run_experiment(baseline_dir, fine_dir, output_dir, *, replay=False):
    """Fit or replay both tasks, keeping checkpoints and donor scores private."""
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime for scGPT adaptation.")
    records = []
    for task, tokens in task_tokens(Path(baseline_dir), Path(fine_dir)):
        records.extend(run_task(task, tokens, Path(output_dir) / task.task, replay=replay))
        del tokens
        torch.cuda.empty_cache()
    return write_results(records, Path(output_dir) / "aggregate")
