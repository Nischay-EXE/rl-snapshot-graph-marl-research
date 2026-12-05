"""Build a training-only demand-similarity graph for Azure Functions 2021.

This graph is a coordination proxy derived from synchronized demand patterns.
It is not a function-call or service-dependency graph.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_training_matrix(path: Path, functions: list[str], train_days: list[int],
                         epochs_per_day: int) -> np.ndarray:
    rows_by_day: dict[int, list[list[float]]] = {int(day): [] for day in train_days}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            if day not in rows_by_day:
                raise ValueError(
                    f"{path} contains day {day}, which is not listed as a training day"
                )
            rows_by_day[day].append([float(row[name]) for name in functions])

    missing = [day for day, rows in rows_by_day.items() if len(rows) != epochs_per_day]
    if missing:
        raise ValueError(
            "Every training day must have exactly "
            f"{epochs_per_day} rows; invalid days: {missing}"
        )
    return np.concatenate(
        [np.asarray(rows_by_day[day], dtype=np.float64) for day in train_days], axis=0
    )


def build_edges(matrix: np.ndarray, neighbors: int, min_correlation: float,
                min_coactive_bins: int) -> tuple[list[list[int]], list[dict]]:
    """Use symmetric top-k neighbors by positive Pearson correlation of log1p demand."""
    n_functions = matrix.shape[1]
    transformed = np.log1p(matrix)
    candidates: list[list[tuple[float, int, int]]] = [[] for _ in range(n_functions)]

    for u in range(n_functions):
        for v in range(u + 1, n_functions):
            overlap = int(np.count_nonzero((matrix[:, u] > 0) & (matrix[:, v] > 0)))
            if overlap < min_coactive_bins:
                continue
            x, y = transformed[:, u], transformed[:, v]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            corr = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(corr) and corr >= min_correlation:
                candidates[u].append((corr, v, overlap))
                candidates[v].append((corr, u, overlap))

    # Select each node's strongest qualifying neighbors, then symmetrize the
    # union so messages flow both ways along every chosen similarity relation.
    selected_pairs: set[tuple[int, int]] = set()
    pair_stats: dict[tuple[int, int], tuple[float, int]] = {}
    for u, options in enumerate(candidates):
        for corr, v, overlap in sorted(options, key=lambda item: (-item[0], item[1]))[:neighbors]:
            pair = (min(u, v), max(u, v))
            selected_pairs.add(pair)
            pair_stats[pair] = (corr, overlap)

    details = [
        {"source": u, "target": v, "pearson_log1p": pair_stats[(u, v)][0],
         "coactive_bins": pair_stats[(u, v)][1]}
        for u, v in sorted(selected_pairs)
    ]
    edges = [[u, v] for u, v in sorted(selected_pairs)]
    edges += [[v, u] for u, v in sorted(selected_pairs)]
    return edges, details


def build(metadata_path: Path, train_path: Path, output_path: Path, neighbors: int = 2,
          min_correlation: float = 0.25, min_coactive_bins: int = 10,
          training_days: list[int] | None = None) -> dict:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    allowed_days = [int(day) for day in metadata["train_days"]]
    train_days = allowed_days if training_days is None else training_days
    if not train_days or any(day not in allowed_days for day in train_days):
        raise ValueError(f"training_days must be a nonempty subset of {allowed_days}")
    matrix = read_training_matrix(train_path, metadata["functions"], train_days,
                                  int(metadata["epochs_per_day"]))
    edges, details = build_edges(matrix, neighbors, min_correlation, min_coactive_bins)

    graph_method = {
        "name": "training_only_demand_similarity",
        "similarity": "Pearson correlation of log1p 5-minute invocation counts",
        "selection": "Symmetric union of each function's top-k qualifying neighbors",
        "neighbors_per_function": neighbors,
        "minimum_correlation": min_correlation,
        "minimum_coactive_bins": min_coactive_bins,
        "training_days_used": train_days,
        "training_bins_used": int(matrix.shape[0]),
        "observed_dependency_graph": False,
    }
    output = dict(metadata)
    output["graph_edges"] = edges
    output["graph_edge_details"] = details
    output["graph_method"] = graph_method
    output["graph_semantics"] = (
        "Symmetric demand-similarity coordination graph from training days only. "
        "Edges indicate correlated invocation patterns; they are not observed "
        "function-call or service-dependency links."
    )
    output["limitations"] = list(metadata.get("limitations", []))
    proxy_note = (
        "Graph edges are a demand-similarity proxy computed from training days only; "
        "they do not represent observed function-call dependencies."
    )
    if proxy_note not in output["limitations"]:
        output["limitations"].append(proxy_note)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    degree = np.zeros(len(metadata["functions"]), dtype=int)
    for u, v in edges:
        degree[u] += 1
    return {
        "metadata": str(output_path),
        "functions": len(metadata["functions"]),
        "undirected_similarity_pairs": len(details),
        "directed_edges_for_gat": len(edges),
        "isolated_functions": int(np.count_nonzero(degree == 0)),
        "degree_by_function_index": degree.tolist(),
        "graph_method": graph_method,
        "edge_details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/azure2021/azure2021_trace_metadata.json")
    parser.add_argument("--train", default="data/azure2021/azure2021_train.csv")
    parser.add_argument(
        "--output", default="data/azure2021/azure2021_trace_metadata_demand_graph.json"
    )
    parser.add_argument("--neighbors", type=int, default=2,
                        help="maximum qualifying neighbors selected per function")
    parser.add_argument("--min-correlation", type=float, default=0.25)
    parser.add_argument("--min-coactive-bins", type=int, default=10,
                        help="minimum simultaneous nonzero training bins for an edge")
    parser.add_argument("--training-days", type=int, nargs="+", default=None,
                        help="optional subset of metadata training days used to construct the graph")
    args = parser.parse_args()
    if args.neighbors < 1 or args.min_coactive_bins < 1:
        parser.error("neighbors and min-coactive-bins must be positive")
    if not -1.0 <= args.min_correlation <= 1.0:
        parser.error("min-correlation must be in [-1, 1]")
    print(json.dumps(build(Path(args.metadata), Path(args.train), Path(args.output),
                           args.neighbors, args.min_correlation,
                           args.min_coactive_bins, args.training_days), indent=2))


if __name__ == "__main__":
    main()
