#!/usr/bin/env python3
"""Run a small CUDA comparison using two AIDA support-ablation notebook revisions."""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


BRANCH = "scgpt_support_ablation"
LABELS = ("naive_B", "memory_B_IGHMhi", "memory_B_IGHMlo", "atypical_B")
SOURCE_POPULATIONS = ("Singaporean Chinese", "Singaporean Malay", "Singaporean Indian", "Japanese", "Korean")
CELL_KEYS = ("soma_joinid", "observation_joinid")
DONOR_KEYS = ("donor_id", "census_donor_id")
BUDGETS = (5, 20)
METHODS = ("frozen", "qv_lora", "all_projection_lora")
ARMS = {f"{method}_{budget}" for budget in BUDGETS for method in METHODS}
TOLERANCE = 1e-10
FROZEN_CALLS = {
    "base": {"train": 2, "validation": 2, "query": 2},
    "patched": {"train": 2, "validation": 1, "query": 1},
}


class PreflightError(ValueError):
    """An attachment validation failure with no cell or donor identifiers."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_argument(value):
    value = value.lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise argparse.ArgumentTypeError("expected a 64-character SHA-256 hexadecimal digest")
    return value


def check_preflight(condition, message):
    if not condition:
        raise PreflightError(message)


def manifest_audit(obs, draws):
    """Check the complete four-label benchmark and the actual support-ablation masks."""
    required = {*CELL_KEYS, *DONOR_KEYS, "split", "population", "author_cell_type"}
    check_preflight(required <= set(obs.columns), "Manifest missing required cell, donor or split columns")
    obs = obs.loc[obs.author_cell_type.isin(LABELS)].copy()
    check_preflight(not obs.empty, "Manifest has no rows in the four benchmark classes")
    for column in (*CELL_KEYS, *DONOR_KEYS, "split", "population"):
        values = obs[column]
        check_preflight(values.notna().all() and values.astype(str).str.strip().ne("").all(),
                        f"Missing identifier or value in {column}")
    for key in CELL_KEYS:
        check_preflight(obs[key].is_unique, f"Duplicate {key} in four-label benchmark")
    check_preflight(obs.split.isin(("train", "val", "test")).all(), "Unexpected benchmark split label")
    pairs = obs[list(DONOR_KEYS)].drop_duplicates()
    check_preflight(all(pairs[key].is_unique for key in DONOR_KEYS),
                    "Analysis and original donor IDs do not map one-to-one")

    def overlaps(rows, grouping):
        counts = {key: int(rows.groupby(key, observed=True)[grouping].nunique().gt(1).sum())
                  for key in DONOR_KEYS}
        check_preflight(not any(counts.values()), f"Donor overlap across {grouping} assignments")
        return counts

    split_overlaps = overlaps(obs, "split")
    overlaps(obs, "population")
    entries = draws.get("0") if isinstance(draws, dict) else None
    check_preflight(isinstance(entries, list), "Support draw file must supply a seed-0 list")
    support = entries[:max(BUDGETS)]
    check_preflight(len(support) == max(BUDGETS) and all(isinstance(donor, str) and donor.strip() for donor in support)
                    and len(set(support)) == max(BUDGETS), "Seed-0 prefix must have 20 distinct nonblank donor IDs")

    source = obs.population.isin(SOURCE_POPULATIONS)
    thai = obs.population.eq("Thai")
    train, validation, test = (obs.split.eq(split) for split in ("train", "val", "test"))
    obs["role"] = ""
    obs.loc[source & train, "role"] = "source"
    obs.loc[source & validation, "role"] = "validation"
    obs.loc[thai & train & obs.donor_id.isin(support), "role"] = "support"
    obs.loc[thai & test, "role"] = "query"
    assigned = obs.loc[obs.role.ne("")].reset_index(drop=True)
    role_overlaps = overlaps(assigned, "role")
    benchmark_rows = {split: int(count) for split, count in obs.split.value_counts().items()}
    role_counts = cohort_counts(assigned)
    expected = {"source": 25533, "validation": 4062, "query": 1489}
    check_preflight(all(role_counts.get(role, {}).get("cells") == cells for role, cells in expected.items())
                    and role_counts["query"]["donors"] == 18,
                    "Full source, validation or Thai query counts differ from the notebook contract")

    def support_masks(rows):
        donor_sets, cell_sets, counts = {}, {}, {}
        for budget in BUDGETS:
            prefix = set(support[:budget])
            selected = rows.loc[rows.role.eq("support") & rows.donor_id.isin(prefix)]
            donor_sets[budget] = set(selected.donor_id)
            cell_sets[budget] = set(selected.soma_joinid)
            check_preflight(donor_sets[budget] == prefix and selected.census_donor_id.nunique() == budget,
                            f"Budget {budget} does not resolve to the exact eligible Thai training prefix")
            counts[str(budget)] = {"donors": budget, "cells": len(selected),
                                   "classes": int(selected.author_cell_type.nunique())}
        low, high = BUDGETS
        check_preflight(donor_sets[low] < donor_sets[high] and cell_sets[low] < cell_sets[high],
                        "The 5-donor support mask is not strictly nested within the 20-donor mask")
        return counts

    full_support = support_masks(assigned)
    try:
        pilot = choose_pilot_rows(capped_notebook_rows(assigned), support)
    except ValueError as error:
        raise PreflightError(str(error)) from None
    return {"benchmark_cells_by_split": benchmark_rows, "full_role_counts": role_counts,
            "split_overlaps": split_overlaps, "role_overlaps": role_overlaps,
            "full_support_budgets": full_support, "pilot_role_counts": cohort_counts(pilot),
            "pilot_support_budgets": support_masks(pilot)}


def cohort_counts(rows):
    return {role: {"cells": len(group), "donors": int(group.donor_id.nunique()),
                   "classes": int(group.author_cell_type.nunique())}
            for role, group in rows.groupby("role", observed=True)}


def capped_notebook_rows(obs):
    import numpy as np

    # Preserve the original deterministic per-role/donor/class cap order.
    rng = np.random.default_rng(0)
    selected = list(obs.index[obs.role.eq("query")])
    for (role, _, _), group in obs.loc[obs.role.ne("query")].groupby(
            ["role", "donor_id", "author_cell_type"], observed=True):
        size = min(len(group), 8 if role == "support" else 3)
        selected.extend(rng.choice(group.index, size=size, replace=False))
    return obs.loc[sorted(selected)].reset_index(drop=True)


def input_preflight(paths):
    observed = {name: sha256(getattr(paths, name)) for name in ("manifest", "draws")}
    expected = {name: getattr(paths, f"expected_{name}_sha256") for name in observed}
    matches = None if expected["manifest"] is None else {name: observed[name] == expected[name] for name in observed}
    report = {"passed": False, "input_sha256": observed, "expected_sha256_match": matches,
              "provenance": "unverified"}
    if matches is not None and not all(matches.values()):
        return dict(report, provenance="sha256_mismatch", error="Attachment hashes differ from the expected pair")
    if matches is not None:
        report["provenance"] = "matched_expected_hashes"

    try:
        import pandas as pd
        obs = pd.read_parquet(paths.manifest)
        draws = read_json(paths.draws)
    except (ImportError, OSError, TypeError, ValueError):
        return dict(report, error="Could not read manifest Parquet or draw JSON. Check both files and pandas/pyarrow.")
    try:
        report["cohort"] = manifest_audit(obs, draws)
    except PreflightError as error:
        return dict(report, error=str(error))
    return dict(report, passed=True)


def fragments(notebook):
    """Read only literal source from the selected notebook branch."""
    cells = read_json(notebook)["cells"]
    shared = {}
    selected = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("RUN_EXPERIMENT = "):
            for node in ast.parse(source).body:
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "SCGPT_COHORT_AUDIT":
                    shared["SCGPT_COHORT_AUDIT"] = ast.literal_eval(node.value)
        if not source.startswith(f"if RUN_EXPERIMENT == {BRANCH!r}:"):
            continue
        block = ast.parse(source).body[0]
        for statement in block.body:
            node = statement.value if isinstance(statement, ast.Expr) else None
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "program.append":
                require(len(node.args) == 1 and not node.keywords, "Unexpected program.append call")
                arg = node.args[0]
                selected.append(shared[arg.id] if isinstance(arg, ast.Name) else ast.literal_eval(arg))
    require(len(selected) in {23, 24}, f"Unexpected {BRANCH} program in {notebook}")
    require(all(isinstance(part, str) for part in selected), "Non-source notebook fragment")
    return "".join(selected)


def replace_once(source, old, new):
    require(source.count(old) == 1, f"Unsupported notebook source near {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def minimal_cover(donor_labels):
    """Find a minimum donor cover with deterministic tie-breaking over four labels."""
    complete = (1 << len(LABELS)) - 1
    choices = {0: ()}
    for donor, labels in sorted(donor_labels.items()):
        bits = sum(1 << index for index, label in enumerate(LABELS) if label in labels)
        for covered, group in list(choices.items()):
            best = choices.get(covered | bits)
            candidate = (*group, donor)
            if best is None or (len(candidate), candidate) < (len(best), best):
                choices[covered | bits] = candidate
    require(complete in choices, "Pilot role cannot cover all four AIDA labels")
    return choices[complete]


def choose_pilot_rows(obs, support_order):
    """Select an ordered fixed subset from the notebook's original capped rows."""
    require(len(support_order) == 20 and len(set(support_order)) == 20,
            "Expected the original seed-0 draw of 20 distinct Thai support donors")
    indices = []
    for role in ("source", "support", "validation", "query"):
        rows = obs.loc[obs.role.eq(role)]
        donors = {donor: set(group.author_cell_type)
                  for donor, group in rows.groupby("donor_id", observed=True)}
        if role == "support":
            require(set(donors) == set(support_order), "Support cohort differs from the original draw")
            selected = support_order
        else:
            selected = minimal_cover(donors)
            if role == "query" and len(selected) == 1:
                spare = sorted(donors.keys() - set(selected))
                require(spare, "Pilot requires two query donors")
                selected = (*selected, spare[0])
        eligible = rows.loc[rows.donor_id.isin(selected)].sort_values("soma_joinid")
        head = eligible.groupby(["donor_id", "author_cell_type"], observed=True).head(2)
        indices.extend(head.index)
    chosen = obs.loc[sorted(indices)].reset_index(drop=True)
    for column in ("donor_id", "census_donor_id"):
        require(chosen[column].notna().all(), f"Missing {column} in pilot cohort")
        require(chosen.groupby(column, observed=True).role.nunique().eq(1).all(),
                f"Pilot donor overlap in {column}")
    require(chosen.soma_joinid.is_unique, "Pilot soma_joinid is not unique")
    return chosen


def wrap_execution(source, paths, job):
    """Pin local input paths and add observation-only instrumentation."""
    old = 'input_root = Path("/kaggle/input")\nobs_matches = list(input_root.rglob("b4_evaluation_obs.parquet"))\n'
    source = replace_once(source, old, f"obs_matches = [Path({str(paths.manifest)!r})]\n")
    source = replace_once(source, 'draws_path = obs_path.with_name("support_donor_draws.json")',
                          f"draws_path = Path({str(paths.draws)!r})")
    source = replace_once(source, 'run_dir = project / "aida_scgpt_pilot" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")',
                          f"run_dir = Path({str(job)!r})")
    old = 'model_dir = project / "scgpt_baseline/full/model/scGPT_human"'
    source = replace_once(source, old, f"model_dir = Path({str(paths.model_dir)!r})")
    source = replace_once(source, 'if not all((model_dir / f).is_file() for f in ("args.json", "vocab.json", "best_model.pt")):\n'
                          '    model_dir = Path(snapshot_download("wanglab/scGPT-human",\n'
                          '        allow_patterns=["best_model.pt", "args.json", "vocab.json"]))',
                          'assert all((model_dir / f).is_file() for f in ("args.json", "vocab.json", "best_model.pt"))')
    start = source.index('path = Path(tempfile.mkdtemp(prefix="aida_counts_"))')
    end = source.index('source = ad.read_h5ad(path, backed="r")', start)
    source = source[:start] + f"path = Path({str(paths.counts)!r})\n" + source[end:]
    source = replace_once(source, "path.unlink()\n", "")
    marker = 'obs = obs.loc[sorted(selected)].reset_index(drop=True)\n'
    source = replace_once(source, marker, marker + 'obs = choose_pilot_rows(obs, support_order)\n')
    if 'def predict(model, batches):\n' in source:
        # Add an index tensor to the legacy loaders so observations come from the
        # actual evaluated batches. Leave model inputs, labels, and batching alone.
        source = replace_once(source, 'torch.from_numpy(y[idx]))',
                              'torch.from_numpy(y[idx]), torch.from_numpy(idx))')
        source = replace_once(source, '    for step, (genes, expr, _) in enumerate(batches, start=1):\n',
                              '    row_batches = []\n'
                              '    for step, (genes, expr, _, rows) in enumerate(batches, start=1):\n'
                              '        row_batches.append(rows)\n')
        source = replace_once(source, '    return TensorDataset(features, torch.from_numpy(y[np.flatnonzero(mask)]))',
                              '    return TensorDataset(features, torch.from_numpy(y[np.flatnonzero(mask)]), '
                              'torch.cat(row_batches))')
        source = replace_once(source, '    for *inputs, _ in batches:', '    for *inputs, _, rows in batches:')
        source = replace_once(source, '    genes, expr, _ = next(iter(val_loader))',
                              '    genes, expr, _, _ = next(iter(val_loader))')
        source = replace_once(source, '        for step, (*inputs, labels) in enumerate(batches, start=1):',
                              '        for step, (*inputs, labels, _) in enumerate(batches, start=1):')
        source = replace_once(source, 'def predict(model, batches):\n    model.eval()\n    preds = []\n',
                              'def predict(model, batches):\n    model.eval()\n    preds = []\n    row_batches = []\n')
        source = replace_once(source, '    for *inputs, _, rows in batches:\n',
                              '    for *inputs, _, rows in batches:\n        row_batches.append(rows)\n')
    source = replace_once(source, '    for *inputs, _, rows in batches:\n',
                          '    label_batches = []\n    for *inputs, labels, rows in batches:\n'
                          '        label_batches.append(labels)\n')
    source = replace_once(source, '    return np.concatenate(preds)\n',
                          '    return observe_predictions(torch.cat(row_batches).numpy(), '
                          'torch.cat(label_batches).numpy(), np.concatenate(preds))\n')
    marker = 'val_mask, query_mask = obs.role.eq("validation"), obs.role.eq("query")\n'
    source = replace_once(source, marker, INSTRUMENTATION + "\n" + marker)
    marker = '    name = f"{method}_{k}"\n'
    source = replace_once(source, marker, marker + '    active_arm = name\n')
    marker = '    torch.manual_seed(SEED)\n'
    source = replace_once(source, marker, '    train_rows_by_arm[name] = row_ids(np.flatnonzero(train_mask))\n' + marker)
    prelude = (f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
               f"from {Path(__file__).stem} import choose_pilot_rows\n")
    program = "import sys\n" + prelude + source + "\n" + TRACE_OUTPUT
    compile(program, str(job / "notebook_program.py"), "exec")
    return program


INSTRUMENTATION = '''
import hashlib
import importlib.metadata

raw_cache = cache_features
frozen_seconds, evaluation_rows, train_rows_by_arm = [], {}, {}
frozen_warmup_rows = 0


def row_ids(indices):
    return obs.iloc[np.asarray(indices, dtype=np.int64)].soma_joinid.astype(str).tolist()


def warm_frozen_encoder(model, mask):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        genes, expr, _, _ = next(iter(loader(mask)))
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
            model.features(genes.to(device, non_blocking=True).long(),
                           expr.to(device, non_blocking=True))
    return len(genes)


def cache_features(model, mask, split):
    global frozen_warmup_rows
    if frozen_warmup_rows == 0:
        assert split == "train"
        frozen_warmup_rows = warm_frozen_encoder(model, mask)
        print(f"Warmed frozen encoder with {frozen_warmup_rows} rows", flush=True)
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    encoded = raw_cache(model, mask, split)
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated()
    frozen_seconds.append({"arm": active_arm, "split": split,
                           "rows": len(encoded), "seconds": elapsed,
                           "peak_allocated_bytes": peak_bytes,
                           "peak_extra_allocated_bytes": peak_bytes - baseline_bytes})
    np.testing.assert_array_equal(encoded.tensors[-1].numpy(), np.flatnonzero(mask))
    return encoded


def observe_predictions(rows, actual_labels, result):
    roles = obs.iloc[rows].role.unique().tolist()
    assert len(roles) == 1 and roles[0] in ("validation", "query")
    stage = roles[0]
    assert stage not in evaluation_rows.setdefault(active_arm, {})
    np.testing.assert_array_equal(rows, np.flatnonzero(obs.role.eq(stage)))
    np.testing.assert_array_equal(actual_labels, y[rows])
    assert len(result) == len(rows)
    evaluation_rows[active_arm][stage] = {"row_ids": row_ids(rows), "labels": actual_labels.tolist(),
                                          "predictions": result.tolist()}
    return result
'''

TRACE_OUTPUT = '''
cohort = {role: {"cells": int(len(rows)), "donors": int(rows.donor_id.nunique()),
                 "classes": int(rows.author_cell_type.nunique())}
          for role, rows in obs.groupby("role", observed=True)}
environment = {package: importlib.metadata.version(package) for package in
               ("torch", "numpy", "scipy", "pandas", "scikit-learn", "pyarrow", "anndata", "scgpt")}
environment.update({"python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(),
                    "cuda": torch.version.cuda, "capability": list(torch.cuda.get_device_capability()),
                    "cudnn": torch.backends.cudnn.version(),
                    "autocast": str(amp_dtype)})
trace = {"cohort": cohort, "environment": environment, "selected_rows": row_ids(np.arange(len(obs))),
         "token_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
         "value_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
         "fit_rows": train_rows_by_arm, "evaluation": evaluation_rows,
         "frozen_encoding": frozen_seconds, "frozen_warmup_rows": frozen_warmup_rows}
(run_dir / "parity_trace.json").write_text(json.dumps(trace, indent=2, sort_keys=True, allow_nan=False) + "\\n")
'''


def read_run(job):
    trace = read_json(job / "parity_trace.json")
    summary = read_json(job / "summary.json")
    with (job / "query_predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(set(trace["evaluation"]) == set(trace["fit_rows"]) == set(summary["query_macro_f1"]) == ARMS,
            "Expected all six comparison arms")
    ids = [row["soma_joinid"] for row in rows]
    for arm, stages in trace["evaluation"].items():
        require(set(stages) == {"validation", "query"}, f"Missing evaluation stage in {arm}")
        require(stages["query"]["row_ids"] == ids, f"Query export order differs in {arm}")
        require([LABELS[label] for label in stages["query"]["labels"]] == [row["author_cell_type"] for row in rows],
                f"Query export labels differ in {arm}")
        require([LABELS[pred] for pred in stages["query"]["predictions"]] == [row[arm] for row in rows],
                f"Query export predictions differ in {arm}")
    return trace, summary


def max_metric_delta(left, right):
    if isinstance(left, dict):
        require(isinstance(right, dict) and left.keys() == right.keys(), "Metric keys differ")
        return max(max_metric_delta(left[key], right[key]) for key in left)
    if isinstance(left, list):
        require(isinstance(right, list) and len(left) == len(right), "Metric lengths differ")
        return max(max_metric_delta(a, b) for a, b in zip(left, right, strict=True))
    require(math.isfinite(left) and math.isfinite(right), "Nonfinite metric")
    return abs(left - right)


def timing(trace, expected):
    result = {}
    for split, calls in expected.items():
        events = [row for row in trace["frozen_encoding"] if row["split"] == split]
        require(len(events) == calls, f"Expected {calls} frozen {split} encodings, observed {len(events)}")
        result[split] = {"calls": calls, "cells_encoded": sum(row["rows"] for row in events),
                         "seconds": sum(row["seconds"] for row in events)}
        for metric in ("peak_allocated_bytes", "peak_extra_allocated_bytes"):
            if events and all(metric in row for row in events):
                result[split][metric] = max(row[metric] for row in events)
    return result


def comparison(left, right, left_name="base", right_name="patched"):
    left_trace, left_summary = left
    right_trace, right_summary = right
    keys = ("cohort", "environment", "selected_rows", "token_sha256", "value_sha256", "fit_rows",
            "frozen_warmup_rows")
    checks = {f"same_{key}": left_trace[key] == right_trace[key] for key in keys}
    mismatches = {}
    for arm in sorted(ARMS):
        mismatches[arm] = {}
        for stage in ("validation", "query"):
            left_stage = left_trace["evaluation"][arm][stage]
            right_stage = right_trace["evaluation"][arm][stage]
            mismatches[arm][stage] = {}
            for key in ("row_ids", "labels", "predictions"):
                matches = sum(a == b for a, b in zip(left_stage[key], right_stage[key]))
                mismatches[arm][stage][key] = max(len(left_stage[key]), len(right_stage[key])) - matches
    checks["same_evaluation"] = all(
        count == 0 for stages in mismatches.values() for metrics in stages.values() for count in metrics.values())
    differences = {key: max_metric_delta(left_summary[key], right_summary[key])
                   for key in ("query_macro_f1", "contrasts")}
    checks["metrics_within_tolerance"] = max(differences.values()) <= TOLERANCE
    left_times = timing(left_trace, FROZEN_CALLS[left_name.removesuffix("_reversed")])
    right_times = timing(right_trace, FROZEN_CALLS[right_name.removesuffix("_reversed")])
    warmup = {left_name: left_trace["frozen_warmup_rows"], right_name: right_trace["frozen_warmup_rows"]}
    require(all(rows > 0 for rows in warmup.values()), "Missing frozen-encoder warm-up")
    return {"passed": all(checks.values()), "checks": checks, "metric_tolerance": TOLERANCE,
            "evaluation_mismatch_counts": mismatches,
            "max_metric_absolute_differences": differences, "environment": left_trace["environment"],
            "cohort": left_trace["cohort"], "query_macro_f1": {
                left_name: left_summary["query_macro_f1"], right_name: right_summary["query_macro_f1"]},
            "paired_contrasts": {left_name: left_summary["contrasts"], right_name: right_summary["contrasts"]},
            "frozen_warmup_rows": warmup,
            "frozen_encoding": {left_name: left_times, right_name: right_times},
            "frozen_encoding_seconds_delta": {split: right_times[split]["seconds"] - left_times[split]["seconds"]
                                               for split in left_times}}


def run_side(notebook, name, paths):
    require(all(sha256(getattr(paths, name)) == expected for name, expected in paths.preflight_hashes.items()),
            "An attachment changed after input preflight")
    side = paths.output_dir / name
    side.mkdir(mode=0o700)
    job = side / "run"
    program = side / "notebook_program.py"
    program.write_text(wrap_execution(fragments(notebook), paths, job))
    print(f"Running {name}; log: {side / 'run.log'}", flush=True)
    with (side / "run.log").open("w") as stream:
        subprocess.run([sys.executable, "-u", str(program)], stdout=stream, stderr=subprocess.STDOUT, check=True)
    return read_run(job)


def self_test():
    labels = set(LABELS)
    assert minimal_cover({"D": labels}) == ("D",)
    assert minimal_cover({"B": labels, "A": labels}) == ("A",)
    assert minimal_cover({"B": set(LABELS[:2]), "A": set(LABELS[2:]), "C": {LABELS[0]}}) == ("A", "B")
    try:
        minimal_cover({"A": {LABELS[0]}})
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted incomplete label coverage")
    assert max_metric_delta({"a": [0.5, 0.25]}, {"a": [0.75, 0.25]}) == 0.25
    assert timing({"frozen_encoding": [{"split": "query", "rows": 3, "seconds": 0.5}]}, {"query": 1}) == {
        "query": {"calls": 1, "cells_encoded": 3, "seconds": 0.5}}
    profiled = timing({"frozen_encoding": [
        {"split": "query", "rows": 3, "seconds": 0.5,
         "peak_allocated_bytes": 100, "peak_extra_allocated_bytes": 30},
        {"split": "query", "rows": 2, "seconds": 0.25,
         "peak_allocated_bytes": 90, "peak_extra_allocated_bytes": 40},
    ]}, {"query": 2})
    assert profiled == {"query": {"calls": 2, "cells_encoded": 5, "seconds": 0.75,
                                  "peak_allocated_bytes": 100, "peak_extra_allocated_bytes": 40}}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.ipynb"
        test_fragments = [f"x = {i}\n" for i in range(23)]
        write_json(path, {"cells": [
            {"cell_type": "code", "source": [f"if RUN_EXPERIMENT == {BRANCH!r}:\n"] +
             [f"    program.append({fragment!r})\n" for fragment in test_fragments]},
            {"cell_type": "code", "source": ["raise RuntimeError('do not execute notebook cells')"]}]})
        assert fragments(path) == "".join(test_fragments)
    print("Offline parity harness checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Validate the manifest and draw attachments without running CUDA.")
    parser.add_argument("--expected-manifest-sha256", type=sha256_argument)
    parser.add_argument("--expected-draws-sha256", type=sha256_argument)
    parser.add_argument("--repeat-reversed", action="store_true",
                        help="Run patched then base in fresh processes to measure within-revision variability.")
    for flag in ("base-notebook", "patched-notebook", "manifest", "draws", "counts", "model-dir", "output-dir"):
        parser.add_argument(f"--{flag}", type=lambda value: Path(value).expanduser().resolve())
    paths = parser.parse_args()
    if paths.self_test:
        self_test()
        return 0
    if (paths.expected_manifest_sha256 is None) != (paths.expected_draws_sha256 is None):
        parser.error("The two expected SHA-256 arguments must be supplied together")
    for name in ("manifest", "output_dir"):
        if getattr(paths, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    paths.draws = paths.draws or paths.manifest.with_name("support_donor_draws.json")
    for path in (paths.manifest, paths.draws):
        if not path.is_file():
            parser.error(f"Input does not exist: {path}")
    paths.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    preflight = input_preflight(paths)
    preflight_path = paths.output_dir / "preflight.json"
    write_json(preflight_path, preflight)
    if not preflight["passed"]:
        print(f"Preflight FAIL. {preflight['error']} Report: {preflight_path}")
        return 1
    print(f"Preflight PASS ({preflight['provenance']}). Report: {preflight_path}", flush=True)
    if paths.preflight_only:
        return 0
    paths.preflight_hashes = preflight["input_sha256"]
    for name in ("base_notebook", "patched_notebook", "counts", "model_dir"):
        if getattr(paths, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for the GPU run")
    checkpoint_files = [paths.model_dir / name for name in ("args.json", "vocab.json", "best_model.pt")]
    for path in (paths.base_notebook, paths.patched_notebook, paths.counts, *checkpoint_files):
        if not path.is_file():
            parser.error(f"Input does not exist: {path}")
    notebook_sha256 = {name: sha256(path) for name, path in
                       (("base", paths.base_notebook), ("patched", paths.patched_notebook))}
    require(notebook_sha256["base"] != notebook_sha256["patched"], "Base and patched notebooks are identical")
    for name, path in (("base", paths.base_notebook), ("patched", paths.patched_notebook)):
        wrap_execution(fragments(path), paths, paths.output_dir / name / "run")
    base = run_side(paths.base_notebook, "base", paths)
    patched = run_side(paths.patched_notebook, "patched", paths)
    report = comparison(base, patched)
    report["execution_order"] = ["base", "patched"]
    report["primary_passed"] = report["passed"]
    report["notebook_sha256"] = notebook_sha256
    report["harness_sha256"] = sha256(Path(__file__).resolve())
    report["checkpoint_sha256"] = {path.name: sha256(path) for path in checkpoint_files}
    report["input_sha256"] = {**paths.preflight_hashes, "counts": sha256(paths.counts)}
    report["input_provenance"] = preflight["provenance"]
    report_path = paths.output_dir / "report.json"
    if paths.repeat_reversed:
        # Preserve the primary diagnostics even if a repeat cannot complete.
        reverse = {"execution_order": ["patched_reversed", "base_reversed"], "completed": False}
        report.update(reversed=reverse, passed=False)
        write_json(report_path, report)
        patched_reversed = run_side(paths.patched_notebook, "patched_reversed", paths)
        base_reversed = run_side(paths.base_notebook, "base_reversed", paths)
        reverse["base_vs_patched"] = comparison(base_reversed, patched_reversed, "base_reversed", "patched_reversed")
        reverse["same_revision"] = {
            "base": comparison(base, base_reversed, "base", "base_reversed"),
            "patched": comparison(patched, patched_reversed, "patched", "patched_reversed"),
        }
        reverse["completed"] = True
        report["passed"] = (report["primary_passed"] and reverse["base_vs_patched"]["passed"]
                            and all(result["passed"] for result in reverse["same_revision"].values()))
    write_json(report_path, report)
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
