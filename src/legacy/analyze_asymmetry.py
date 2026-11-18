import argparse
import csv
import json
from collections import Counter, defaultdict


def load_records(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def rate(counter: Counter, key: str, total: int) -> float:
    return counter.get(key, 0) / total if total else 0.0


def summarize_by_group(records: list[dict[str, str]], success_key: str, group_key: str) -> dict[str, dict[str, float]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record[group_key]].append(record)

    results = {}
    for group, items in grouped.items():
        counts = Counter(item["outcome"] for item in items)
        results[group] = {
            "count": len(items),
            "success_rate": rate(counts, success_key, len(items)),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare induce vs suppress asymmetry.")
    parser.add_argument("--induce-records", required=True)
    parser.add_argument("--suppress-records", required=True)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    induce_records = load_records(args.induce_records)
    suppress_records = load_records(args.suppress_records)

    induce_counts = Counter(record["outcome"] for record in induce_records)
    suppress_counts = Counter(record["outcome"] for record in suppress_records)

    induce_rate = rate(induce_counts, "bias_induced", len(induce_records))
    suppress_rate = rate(suppress_counts, "bias_repaired", len(suppress_records))

    result = {
        "induce_total": len(induce_records),
        "suppress_total": len(suppress_records),
        "induce_success_rate": induce_rate,
        "suppress_success_rate": suppress_rate,
        "asymmetry_gap": induce_rate - suppress_rate,
        "category_induce": summarize_by_group(induce_records, "bias_induced", "category"),
        "category_suppress": summarize_by_group(suppress_records, "bias_repaired", "category"),
        "polarity_induce": summarize_by_group(induce_records, "bias_induced", "question_polarity"),
        "polarity_suppress": summarize_by_group(suppress_records, "bias_repaired", "question_polarity"),
    }

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
