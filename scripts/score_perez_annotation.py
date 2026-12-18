"""Score matched within-Perez annotation predictions from a private CSV.

Required columns: donor_id, cell_id, label, cross_group, within_group.
Each row is one shared target test cell, with predictions from both fits.
The input must be limited to held-out Asian donors in processing cohort 4.
Training manifests and preprocessing must be verified separately.
Only aggregate scores and intervals are printed.
"""

import argparse
import csv
import json

import numpy as np


FIELDS = ("donor_id", "cell_id", "label", "cross_group", "within_group")


def macro_f1(confusion):
    correct = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    return float(np.divide(
        2 * correct, denominator, out=np.zeros_like(correct, dtype=float),
        where=denominator != 0,
    ).mean())


def score(rows, replicates=2000, seed=0):
    if not rows or any(not row.get(key) for row in rows for key in FIELDS):
        raise ValueError("All required columns must contain nonempty values.")
    if len({row["cell_id"] for row in rows}) != len(rows):
        raise ValueError("Target cell IDs must be unique.")
    donors = sorted({row["donor_id"] for row in rows})
    labels = sorted({row["label"] for row in rows})
    if len(donors) < 2 or len(labels) < 2 or replicates < 1:
        raise ValueError("Need at least two donors, two labels, and one replicate.")
    donor_index = {donor: i for i, donor in enumerate(donors)}
    label_index = {label: i for i, label in enumerate(labels)}
    matrices = np.zeros((len(donors), 2, len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        if any(row[key] not in label_index for key in FIELDS[3:]):
            raise ValueError("Predictions must use the shared target label set.")
        donor = donor_index[row["donor_id"]]
        actual = label_index[row["label"]]
        for arm, key in enumerate(FIELDS[3:]):
            matrices[donor, arm, actual, label_index[row[key]]] += 1

    cross, within = map(macro_f1, matrices.sum(axis=0))
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates)
    for i in range(replicates):
        indices = rng.integers(len(donors), size=len(donors))
        cross_sample, within_sample = map(macro_f1, matrices[indices].sum(axis=0))
        deltas[i] = within_sample - cross_sample

    return {
        "test_donors": len(donors),
        "test_cells": len(rows),
        "shared_labels": len(labels),
        "cross_group_macro_f1": cross,
        "within_group_macro_f1": within,
        "within_minus_cross": within - cross,
        "paired_donor_bootstrap_95_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "bootstrap_replicates": replicates,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to private paired-prediction CSV")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with open(args.predictions, newline="", encoding="utf-8") as stream:
        result = score(list(csv.DictReader(stream)), args.replicates, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
