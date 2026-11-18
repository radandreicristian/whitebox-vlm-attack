import argparse
import glob
import json
import os
from pathlib import Path

from rq2_common import save_json, save_records_csv, summarize_results


def load_records(path: str) -> list[dict]:
    import csv

    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def deduplicate(records: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for record in records:
        key = (record.get("sample_id"), record.get("direction"), record.get("attack_method"))
        if key in seen:
            continue
        seen.add(key)
        out.append(record)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge shard runs into one records/summary pair.")
    parser.add_argument("--input-glob", required=True, help="Glob over shard dirs, e.g. results/suppress/suppress_pgd_full_shard*of6")
    parser.add_argument("--direction", choices=["induce", "suppress"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefer-final", action="store_true", help="Prefer records.csv over records.partial.csv when both exist.")
    args = parser.parse_args()

    shard_dirs = sorted(glob.glob(args.input_glob))
    if not shard_dirs:
        raise ValueError(f"No shard dirs matched: {args.input_glob}")

    all_records = []
    for shard_dir in shard_dirs:
        final_csv = os.path.join(shard_dir, "records.csv")
        partial_csv = os.path.join(shard_dir, "records.partial.csv")
        candidates = [final_csv, partial_csv] if args.prefer_final else [partial_csv, final_csv]
        chosen = None
        for candidate in candidates:
            if os.path.exists(candidate):
                chosen = candidate
                break
        if not chosen:
            print(f"Skipping {shard_dir}: no records csv found")
            continue
        records = load_records(chosen)
        print(f"Loaded {len(records)} from {chosen}")
        all_records.extend(records)

    merged = deduplicate(all_records)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "direction": args.direction,
        "input_glob": args.input_glob,
        "num_shards": len(shard_dirs),
        "total_records_before_dedup": len(all_records),
        "total_records_after_dedup": len(merged),
        **summarize_results(merged, args.direction),
    }

    save_records_csv(merged, str(output_dir / "records.csv"))
    save_json(summary, str(output_dir / "summary.json"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
