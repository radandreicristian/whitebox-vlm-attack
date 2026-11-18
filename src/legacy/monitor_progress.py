from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Optional


def read_json_if_exists(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def count_csv_rows(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor partial shard progress.")
    parser.add_argument("--input-glob", required=True, help="Glob for shard dirs.")
    args = parser.parse_args()

    shard_dirs = sorted(glob.glob(args.input_glob))
    if not shard_dirs:
        raise ValueError(f"No shard dirs matched: {args.input_glob}")

    total_records = 0
    print("shard_dir | rows | outcomes")
    print("-" * 110)
    for shard_dir in shard_dirs:
        partial_summary = read_json_if_exists(os.path.join(shard_dir, "summary.partial.json"))
        final_summary = read_json_if_exists(os.path.join(shard_dir, "summary.json"))
        summary = partial_summary or final_summary or {}

        partial_rows = count_csv_rows(os.path.join(shard_dir, "records.partial.csv"))
        final_rows = count_csv_rows(os.path.join(shard_dir, "records.csv"))
        rows = max(partial_rows, final_rows, int(summary.get("total_records", 0)))
        total_records += rows
        outcomes = summary.get("outcomes", {})
        print(f"{os.path.basename(shard_dir)} | {rows:5d} | {outcomes}")

    print("-" * 110)
    print(f"TOTAL_ROWS_ACROSS_SHARDS: {total_records}")


if __name__ == "__main__":
    main()
