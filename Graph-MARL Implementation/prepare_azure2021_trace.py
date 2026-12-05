"""Convert the official Azure Functions 2021 invocation trace into daily bins.

Application and function selection use training-period invocations only. The
trace has no invocation-call graph, so this script records a complete directed
coordination graph as an explicit MARL assumption, not as observed dependencies.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SECONDS_PER_DAY = 24 * 60 * 60


def invocation_start(row: dict[str, str]) -> float:
    """The trace provides end time and duration; infer arrival/start time."""
    return float(row["end_timestamp"]) - float(row["duration"])


def select_application(source: Path, train_seconds: float, horizon_seconds: float,
                       min_functions: int):
    app_calls: Counter[str] = Counter()
    app_function_calls: dict[str, Counter[str]] = defaultdict(Counter)
    raw_rows = 0
    negative_starts = 0
    out_of_horizon = 0

    with source.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_rows += 1
            start = invocation_start(row)
            if not math.isfinite(start):
                raise ValueError(f"Non-finite invocation timestamp on row {raw_rows + 1}")
            if start < 0:
                negative_starts += 1
                continue
            if start >= horizon_seconds:
                out_of_horizon += 1
                continue
            if start < train_seconds:
                app = row["app"]
                func = row["func"]
                app_calls[app] += 1
                app_function_calls[app][func] += 1

    eligible = [app for app, calls in app_calls.most_common()
                if len(app_function_calls[app]) >= min_functions]
    if not eligible:
        raise ValueError(f"No training application has at least {min_functions} functions")
    selected_app = eligible[0]
    function_counts = app_function_calls[selected_app]
    functions = [func for func, _ in function_counts.most_common()]
    return (selected_app, functions, function_counts, app_calls[selected_app],
            raw_rows, negative_starts, out_of_horizon)


def write_split(path: Path, days: list[int], data, functions: list[str], epochs_per_day: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["day", "epoch", *functions])
        for day in days:
            for epoch in range(epochs_per_day):
                writer.writerow([day + 1, epoch, *data[day][epoch]])


def prepare(source: Path, outdir: Path, train_days: int = 10, test_days: int = 4,
            bin_seconds: int = 300, min_functions: int = 3):
    if not source.is_file():
        raise FileNotFoundError(source)
    if train_days < 1 or test_days < 1 or min_functions < 2:
        raise ValueError("train/test days must be positive and min_functions at least 2")
    if bin_seconds < 1 or SECONDS_PER_DAY % bin_seconds:
        raise ValueError("bin_seconds must divide evenly into 86400 seconds")

    horizon_days = train_days + test_days
    horizon_seconds = horizon_days * SECONDS_PER_DAY
    train_seconds = train_days * SECONDS_PER_DAY
    epochs_per_day = SECONDS_PER_DAY // bin_seconds
    (selected_app, functions, function_counts, selected_train_calls,
     raw_rows, negative_starts, out_of_horizon) = select_application(
        source, train_seconds, horizon_seconds, min_functions)
    function_index = {func: i for i, func in enumerate(functions)}
    daily = {day: [[0] * len(functions) for _ in range(epochs_per_day)]
             for day in range(horizon_days)}
    excluded_unseen_test = 0
    selected_test_calls = 0
    selected_train_calls_binned = 0

    with source.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["app"] != selected_app:
                continue
            start = invocation_start(row)
            if not 0 <= start < horizon_seconds:
                continue
            day = int(start // SECONDS_PER_DAY)
            if row["func"] not in function_index:
                if day >= train_days:
                    excluded_unseen_test += 1
                continue
            epoch = int((start - day * SECONDS_PER_DAY) // bin_seconds)
            daily[day][epoch][function_index[row["func"]]] += 1
            if day < train_days:
                selected_train_calls_binned += 1
            else:
                selected_test_calls += 1

    outdir.mkdir(parents=True, exist_ok=True)
    train_path = outdir / "azure2021_train.csv"
    test_path = outdir / "azure2021_test.csv"
    write_split(train_path, list(range(train_days)), daily, functions, epochs_per_day)
    write_split(test_path, list(range(train_days, horizon_days)), daily, functions,
                epochs_per_day)

    edges = [[i, j] for i in range(len(functions)) for j in range(len(functions))
             if i != j]
    metadata = {
        "source": "Azure Functions Invocation Trace 2021, official AzurePublicDataset release",
        "source_archive": "AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar",
        "source_file": source.name,
        "license": "CC-BY Attribution",
        "citation": "Yanqi Zhang et al., Faster and Cheaper Serverless Computing on Harvested Resources, SOSP 2021.",
        "trace_rows": raw_rows,
        "selected_app": selected_app,
        "selection_rule": f"Highest-invocation application among apps with at least {min_functions} distinct functions in the training window only.",
        "selected_training_invocations": selected_train_calls_binned,
        "training_invocations_counted_during_selection": selected_train_calls,
        "selected_heldout_invocations": selected_test_calls,
        "heldout_invocations_excluded_unseen_function": excluded_unseen_test,
        "functions": functions,
        "function_training_invocations": {func: function_counts[func] for func in functions},
        "train_days": list(range(1, train_days + 1)),
        "test_days": list(range(train_days + 1, horizon_days + 1)),
        "epochs_per_day": epochs_per_day,
        "seconds_per_epoch": bin_seconds,
        "arrival_time_definition": "end_timestamp - duration; each invocation is counted in the bin containing its inferred start time.",
        "duration_use": "Duration is used only to infer start time. The unchanged simulator does not model per-invocation service durations.",
        "graph_edges": edges,
        "graph_semantics": "Complete directed coordination graph among training-selected functions. The trace has no call/dependency edges; these are assumed coordination links, not measured dependencies.",
        "limitations": [
            "The trace provides invocation start/end timing and duration, but no observed queue, capacity, cold-start, or provisioning outcomes.",
            "Unseen held-out functions are excluded to avoid using test-period information in agent selection.",
            "The paper simulator supplies queue, capacity, latency, cold-start, and reward behavior; reported outcomes are trace-driven simulations, not measurements from Azure.",
            "Azure does not provide function-call dependency links in this release; graph structure is an explicit coordination assumption.",
        ],
        "raw_rows_with_negative_inferred_start_excluded": negative_starts,
        "raw_rows_outside_selected_horizon_excluded": out_of_horizon,
        "train_trace": train_path.name,
        "test_trace": test_path.name,
    }
    metadata_path = outdir / "azure2021_trace_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"train_csv": str(train_path), "test_csv": str(test_path),
            "metadata": str(metadata_path), "selected_app": selected_app,
            "functions": len(functions), "selected_train_invocations": selected_train_calls_binned,
            "selected_test_invocations": selected_test_calls,
            "excluded_unseen_test_invocations": excluded_unseen_test,
            "epochs_per_day": epochs_per_day}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/azure2021_raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt")
    parser.add_argument("--outdir", default="data/azure2021")
    parser.add_argument("--train-days", type=int, default=10)
    parser.add_argument("--test-days", type=int, default=4)
    parser.add_argument("--bin-seconds", type=int, default=300,
                        help="invocation-count bin width; must divide evenly into one day")
    parser.add_argument("--min-functions", type=int, default=3,
                        help="minimum training-period functions for an eligible app")
    args = parser.parse_args()
    result = prepare(Path(args.source), Path(args.outdir), args.train_days,
                     args.test_days, args.bin_seconds, args.min_functions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
