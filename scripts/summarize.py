"""Recompute the project highlights from aggregate CSVs with Python's standard library."""

import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def atlas():
    groups = ("Singaporean Chinese", "Singaporean Malay", "Singaporean Indian",
              "Japanese", "Korean", "Thai")
    print("OneK1K to AIDA | Mean macro-F1 across six populations")
    for row in read("atlas/population_scores.csv"):
        if row["setting"] == "B":
            score = mean(float(row[group]) for group in groups)
            print(f"  {row['method']:<24} {score:.3f}")


def thai():
    print("\nThai B-cell subtypes | 18 held-out donors, 1,200-token UMAP experiment")
    for row in read("thai/aida_bcell_umap_1200_5panel_thai18_heldout_summary.csv"):
        print(f"  {row['method']:<24} {float(row['macro_f1']):.3f}")


def lupus():
    print("\nLupus case classification | 20 held-out donors")
    rows = [r for r in read("lupus/metrics_by_draw.csv") if r["split"] == "target_query"]
    for support, draws in (("0", {"-1"}), ("20", {"0", "1", "2"})):
        print(f"  {support} support donors")
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["budget"] == support and r["method"] == method]
            if len(group) != len(draws) or {r["draw"] for r in group} != draws:
                raise ValueError(f"Unexpected draws for {method} at {support} support donors")
            f1 = mean(float(r["macro_f1"]) for r in group)
            auc = mean(float(r["auroc"]) for r in group)
            print(f"    {method:<41} macro-F1 {f1:.3f}    AUROC {auc:.3f}")


def covid():
    print("\nCOVID-19 cell annotation | Mean macro-F1 from rounded run scores")
    scores = {}
    for row in read("covid/runs.csv"):
        key = (row["train"], row["test"], row["cells_per_class"], row["draw"], row["method"])
        if key in scores:
            raise ValueError(f"Duplicate result for {key}")
        scores[key] = float(row["macro_f1"])

    methods = ("frozen+LR", "frozen+LR (AIDA+target)", "LoRA",
               "LoRA (AIDA→target)", "last-2-layers")
    gains = []
    for train, test in (("B3", "B7"), ("B7", "B3")):
        print(f"  Train {train}, test {test}")
        for budget in ("10", "50", "200", "all"):
            pairs = [(train, test, budget, str(i)) for i in range(1 if budget == "all" else 3)]
            for pair in pairs:
                gains.append(scores[pair + ("LoRA",)] - scores[pair + ("frozen+LR",)])
            values = [mean(scores[p + (method,)] for p in pairs) for method in methods]
            print(f"    {budget:>3} labels/class  frozen LR {values[0]:.3f}    LoRA {values[2]:.3f}")
    if len(scores) != len(methods) * len(gains):
        raise ValueError("Unexpected methods or settings in the COVID-19 results")
    wins = sum(delta > 0 for delta in gains)
    print(f"  LoRA vs. frozen LR, COVID-only training: {wins}/{len(gains)} wins, "
          f"mean paired change {mean(gains):+.3f}")


if __name__ == "__main__":
    atlas()
    thai()
    lupus()
    covid()
