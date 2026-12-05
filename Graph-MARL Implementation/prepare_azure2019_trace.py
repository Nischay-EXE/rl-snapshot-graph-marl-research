"""Prepare an app-level Graph-MARL workload from the paper-cited Azure trace.

Reads the official 14-day tar.xz in place. It selects the busiest app with at
least three functions from day 1 (training-only selection), keeps its three
busiest functions, and reduces each day to 200 simulator epochs. The dataset
does not contain function-call dependencies; output edges are therefore an
explicit complete coordination graph, not observed dependencies.
"""
import argparse
import csv
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def member_rows(archive, name):
    member = archive.extractfile(name)
    if member is None:
        raise FileNotFoundError(f"Missing {name} in Azure trace archive")
    return csv.DictReader((line.decode("utf-8", errors="replace") for line in member))


def app_key(row):
    return row["HashOwner"], row["HashApp"]


def invocation_vector(row):
    return np.fromiter((float(row.get(str(i), 0) or 0) for i in range(1, 1441)),
                       dtype=np.float64, count=1440)


def downsample_day(values, epochs=200):
    bins = np.array_split(np.arange(1440), epochs)
    return np.asarray([values[idx].sum(axis=0) for idx in bins], dtype=np.float64)


def select_application(archive, sample_functions=3):
    app_totals = Counter()
    app_functions = defaultdict(set)
    app_function_totals = defaultdict(Counter)
    for row in member_rows(archive, "invocations_per_function_md.anon.d01.csv"):
        key = app_key(row)
        func = row["HashFunction"]
        total = sum(float(row.get(str(i), 0) or 0) for i in range(1, 1441))
        app_totals[key] += total
        app_functions[key].add(func)
        app_function_totals[key][func] += total
    candidates = [k for k in app_totals if len(app_functions[k]) >= sample_functions]
    if not candidates:
        raise ValueError("No application with enough functions found in day 1")
    chosen = max(candidates, key=lambda k: app_totals[k])
    funcs = [f for f, _ in app_function_totals[chosen].most_common(sample_functions)]
    return chosen, funcs, app_totals[chosen], len(app_functions[chosen])


def prepare(archive_path, outdir, n_functions=3, epochs_per_day=200,
            train_days=10):
    archive_path, outdir = Path(archive_path), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    archive = tarfile.open(archive_path, "r:xz")
    application, functions, day1_invocations, day1_function_count = select_application(
        archive, n_functions)
    daily = {day: np.zeros((1440, len(functions)), dtype=np.float64)
             for day in range(1, 15)}
    function_index = {func: i for i, func in enumerate(functions)}
    for day in range(1, 15):
        name = f"invocations_per_function_md.anon.d{day:02d}.csv"
        for row in member_rows(archive, name):
            if app_key(row) != application:
                continue
            idx = function_index.get(row["HashFunction"])
            if idx is not None:
                daily[day][:, idx] = invocation_vector(row)
    archive.close()

    train = {d: downsample_day(daily[d], epochs_per_day)
             for d in range(1, train_days + 1)}
    test = {d: downsample_day(daily[d], epochs_per_day)
            for d in range(train_days + 1, 15)}
    if not test:
        raise ValueError("Need at least one held-out day after training days")

    def write_split(path, split):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["day", "epoch", *functions])
            writer.writeheader()
            for day, matrix in split.items():
                for epoch, values in enumerate(matrix):
                    writer.writerow({"day": day, "epoch": epoch,
                                     **{func: int(values[i]) for i, func in enumerate(functions)}})

    train_path = outdir / "azure2019_train.csv"
    test_path = outdir / "azure2019_test.csv"
    write_split(train_path, train); write_split(test_path, test)
    edges = [[i, j] for i in range(len(functions)) for j in range(len(functions)) if i != j]
    meta = {
        "source": "Azure Functions Trace 2019, official AzurePublicDataset release",
        "source_archive": archive_path.name,
        "license": "CC-BY Attribution; cite Serverless in the Wild (USENIX ATC 2020).",
        "selected_app": {"HashOwner": application[0], "HashApp": application[1]},
        "app_selection": "Busiest application with at least n_functions in day 1; selection uses training data only.",
        "day1_total_invocations_for_app": day1_invocations,
        "day1_function_count": day1_function_count,
        "functions": functions,
        "graph_edges": edges,
        "graph_semantics": "Complete directed coordination graph among selected functions. Azure trace has no call dependency edges; these are assumed communication links for MARL, not measured function dependencies.",
        "train_days": list(train), "test_days": list(test),
        "epochs_per_day": epochs_per_day,
        "minutes_per_epoch_approx": 1440 / epochs_per_day,
        "train_trace": train_path.name, "test_trace": test_path.name,
        "limitations": [
            "Azure measures invocations per minute; this adapter sums counts into equal-duration simulator epochs.",
            "The paper's simulator supplies queue, capacity, cold-start, and latency behavior; these are not observed in this invocation trace.",
            "Azure allocates resources at application level; per-function agent capacity is an extension abstraction sharing one aggregate app capacity bound.",
            "Function-call dependencies are absent; graph edges are an explicit coordination assumption."
        ]
    }
    (outdir / "azure2019_trace_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True, help="Paper-cited Azure Functions 2019 tar.xz")
    p.add_argument("--outdir", default="data/azure2019")
    p.add_argument("--functions", type=int, default=3)
    p.add_argument("--epochs-per-day", type=int, default=200)
    p.add_argument("--train-days", type=int, default=10)
    a = p.parse_args()
    if a.train_days < 1 or a.train_days >= 14:
        p.error("train-days must be between 1 and 13")
    print(json.dumps(prepare(a.archive, a.outdir, a.functions,
                             a.epochs_per_day, a.train_days), indent=2))


if __name__ == "__main__":
    main()
