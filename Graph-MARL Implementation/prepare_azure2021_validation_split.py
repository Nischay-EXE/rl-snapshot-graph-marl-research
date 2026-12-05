"""Split active Azure 2021 training days 2-3 from validation day 4.

The final held-out days are untouched. This script writes new files and does not
modify the prepared Azure train/test traces.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def split(source: Path, output_dir: Path, train_days: list[int] | None = None,
          validation_days: list[int] | None = None) -> dict:
    if not source.is_file():
        raise FileNotFoundError(source)
    train_days = [2, 3] if train_days is None else train_days
    validation_days = [4] if validation_days is None else validation_days
    if (not train_days or not validation_days
            or set(train_days) & set(validation_days)
            or any(day < 1 or day > 10 for day in train_days + validation_days)):
        raise ValueError("Train and validation days must be distinct days within 1..10")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "azure2021_train_days_02_03.csv"
    val_path = output_dir / "azure2021_validation_day_04.csv"
    counts = {"train_rows": 0, "validation_rows": 0}
    with source.open(newline="", encoding="utf-8") as inp:
        reader = csv.DictReader(inp)
        if reader.fieldnames is None or "day" not in reader.fieldnames:
            raise ValueError("Input CSV must have a day column")
        with train_path.open("w", newline="", encoding="utf-8") as train_file, \
                val_path.open("w", newline="", encoding="utf-8") as val_file:
            train_writer = csv.DictWriter(train_file, fieldnames=reader.fieldnames)
            val_writer = csv.DictWriter(val_file, fieldnames=reader.fieldnames)
            train_writer.writeheader()
            val_writer.writeheader()
            for row in reader:
                day = int(row["day"])
                if day in train_days:
                    train_writer.writerow(row)
                    counts["train_rows"] += 1
                elif day in validation_days:
                    val_writer.writerow(row)
                    counts["validation_rows"] += 1

    return {"train_csv": str(train_path), "validation_csv": str(val_path),
            "train_days": train_days,
            "validation_days": validation_days,
            **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/azure2021/azure2021_train.csv")
    parser.add_argument("--outdir", default="data/azure2021-validation")
    parser.add_argument("--train-days", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--validation-days", type=int, nargs="+", default=[4])
    args = parser.parse_args()
    print(split(Path(args.source), Path(args.outdir), args.train_days,
                args.validation_days))


if __name__ == "__main__":
    main()
