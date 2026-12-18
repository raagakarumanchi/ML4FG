"""Compare edits of the zero-support logistic head from lupus_classification.ipynb.

Run with the matched experiment's output directory and original donor_splits.csv.
Only the source-selected edit and the original head are scored on the support pool.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

SEED = 20261203
COUNTS = {"source_train": 32, "source_val": 8, "target_support_pool": 28}


def load_run(directory, splits):
    manifest = json.loads((directory / "manifest.json").read_text())
    protocol = manifest["protocol"]
    if protocol["matched"] != {"cells": 24, "tokens": 256} or protocol["primary_threshold"] != 0.5:
        raise ValueError("Expected 24 cells, 256 tokens and a 0.5 threshold.")
    if hashlib.sha256(splits.read_bytes()).hexdigest() != manifest["inputs"]["donor_splits_sha256"]:
        raise ValueError("The donor order must match the frozen feature cache.")
    features = directory / "matched_frozen_features.npy"
    if (
        hashlib.sha256(features.read_bytes()).hexdigest()
        != features.with_suffix(".sha256").read_text().strip()
    ):
        raise ValueError("Frozen feature cache checksum mismatch.")
    matrix = np.load(features, mmap_mode="r", allow_pickle=False)
    membership = pd.read_csv(splits, usecols=["split"])["split"].to_numpy()
    if matrix.shape != (len(membership), 512):
        raise ValueError("Expected one 512-dimensional vector per donor.")

    checkpoint = json.loads((directory / "k0_draw-1" / "matched_probe.json").read_text())
    selected = checkpoint["diagnostics"]["selected"]
    if checkpoint["budget"] != 0 or checkpoint["support_ids"] or selected["convergence_warnings"]:
        raise ValueError("Expected a converged source-only classifier.")
    probe = checkpoint["probe"]
    mean, scale = np.asarray(probe["mean"]), np.asarray(probe["scale"])

    def cohort(split):
        rows = membership == split
        skip = (np.flatnonzero(~rows) + 1).tolist()
        y = pd.read_csv(splits, usecols=["y"], skiprows=skip)["y"].to_numpy()
        if len(y) != COUNTS[split] or set(y) != {0, 1}:
            raise ValueError(f"Invalid labels or size for {split}")
        x = matrix[rows].astype(float)
        if split == "source_train":
            sd = x.std(axis=0)
            np.testing.assert_allclose(x.mean(axis=0), mean, rtol=2e-10, atol=2e-12)
            np.testing.assert_allclose(np.where(sd == 0, 1, sd), scale, rtol=2e-10, atol=2e-12)
        return (x - mean) / scale, y

    return cohort, np.asarray(probe["coefficient"][0]), probe["intercept"][0], selected


def residual_pc(x, y):
    residuals = x - np.stack([x[y == k].mean(axis=0) for k in (0, 1)])[y]
    return np.linalg.svd(residuals, full_matrices=False)[2][0]


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        raise ValueError("Degenerate projection direction.")
    return v / norm


def edits(x, y, w, b):
    """Derive all candidate weights and intercepts from source training donors."""
    control, case = (x[y == k].mean(axis=0) for k in (0, 1))
    center = (control + case) / 2
    gap = unit(case - control)
    pc = residual_pc(x, y)
    halves = []
    for i in (0, 1):
        idx = np.concatenate([np.flatnonzero(y == k)[i::2] for k in (0, 1)])
        halves.append(residual_pc(x[idx], y[idx]))
    stable = abs(halves[0] @ halves[1]) >= 0.5
    sham = np.random.default_rng(SEED).normal(size=w.shape)
    logits = x @ w + b
    cutoff = (np.quantile(logits[y == 0], 0.75) + np.quantile(logits[y == 1], 0.25)) / 2
    heads = {"original": (w, b), "midpoint": (w, -(w @ center)), "quartile_midpoint": (w, b - cutoff)}
    for name, axis in (
        ("pc", pc),
        ("pc_preserve_gap", unit(pc - (pc @ gap) * gap)),
        ("sham", unit(sham - (pc @ sham) * pc)),
    ):
        # Project around the class midpoint and fold the projection into the head.
        loading = w @ axis
        heads[name] = w - loading * axis, b + loading * (axis @ center)
    return heads, stable


def macro_f1(tp, tn, n):
    errors = n - tp - tn
    return tp / (2 * tp + errors) + tn / (2 * tn + errors)


def scores(y, logits):
    p = expit(logits)
    tn, fp, fn, tp = np.bincount(2 * y + (p >= 0.5), minlength=4)
    return {
        "donors": len(y),
        "macro_f1": macro_f1(tp, tn, len(y)),
        "auroc": roc_auc_score(y, p),
        "log_loss": np.logaddexp(0, (1 - 2 * y) * logits).mean(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def paired_interval(y, base, edited):
    """Paired 95% interval for the macro-F1 change, stratified by diagnosis."""
    rng = np.random.default_rng(SEED)
    correct = (expit(np.column_stack((base, edited))) >= 0.5) == y[:, None]
    counts = []
    for k in (1, 0):
        group = correct[y == k]
        n = len(group)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10_000)
        counts.append(weights @ group)
    f1 = macro_f1(*counts, len(y))
    return np.quantile(f1[:, 1] - f1[:, 0], [0.025, 0.975])


def compare(cohort, w, b, selected):
    x, y = cohort("source_train")
    xv, yv = cohort("source_val")
    heads, stable = edits(x, y, w, b)
    train = {key: scores(y, x @ a + c) for key, (a, c) in heads.items()}
    val = {key: scores(yv, xv @ a + c) for key, (a, c) in heads.items()}
    for metric in ("macro_f1", "auroc"):
        np.testing.assert_allclose(
            val["original"][metric], selected["validation_" + metric], atol=1e-12, rtol=0
        )
    for name, (a, c) in heads.items():
        if name != "original":
            low, high = paired_interval(yv, xv @ w + b, xv @ a + c)
            val[name].update(delta_macro_f1_low95=low, delta_macro_f1_high95=high)

    def rank(name):
        t, ref = train[name], train["original"]
        v, baseline = val[name], val["original"]
        eligible = (
            t["fn"] <= ref["fn"] + 1
            and t["fp"] <= ref["fp"] + 1
            and t["auroc"] >= ref["auroc"] - 0.02
            and v["auroc"] >= baseline["auroc"]
            and v["macro_f1"] >= baseline["macro_f1"]
            and v["fn"] <= baseline["fn"]
            and v["fp"] <= baseline["fp"]
        )
        if name.startswith("pc"):
            eligible &= stable
            if name == "pc":
                gap = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
                eligible &= gap @ heads[name][0] >= 0.95 * (gap @ w)
        else:
            eligible &= abs(heads[name][1] - b) > 1e-8
        return eligible, v["macro_f1"], v["auroc"], -v["log_loss"]

    # A failed source screen permits a descriptive comparison only.
    winner = max(("midpoint", "pc", "pc_preserve_gap", "quartile_midpoint"), key=rank)
    eligible = rank(winner)[0]
    xt, yt = cohort("target_support_pool")
    a, c = heads[winner]
    original, candidate = xt @ w + b, xt @ a + c
    base, edit = scores(yt, original), scores(yt, candidate)
    low, high = paired_interval(yt, original, candidate)
    adopt = (
        eligible
        and low > 0
        and edit["macro_f1"] > base["macro_f1"]
        and edit["auroc"] >= base["auroc"]
        and edit["log_loss"] <= base["log_loss"]
    )
    rows = [
        dict(split=split, head=head, **metrics)
        for split, results in (("source_train", train), ("source_val", val))
        for head, metrics in results.items()
    ]
    rows.append(dict(split="target_support_pool", head="original", **base, retained=not adopt))
    rows.append(
        dict(
            split="target_support_pool",
            head=winner,
            **edit,
            retained=bool(adopt),
            delta_macro_f1_low95=low,
            delta_macro_f1_high95=high,
        )
    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("donor_splits", type=Path)
    args = parser.parse_args()
    compare(*load_run(args.run_directory, args.donor_splits)).to_csv(sys.stdout, index=False)
