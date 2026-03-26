#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset


def write_jsonl_chunks(path: Path, records: list[dict[str, Any]], records_per_chunk: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if records_per_chunk <= 0:
        raise ValueError("records_per_chunk must be positive.")

    total_chunks = (len(records) + records_per_chunk - 1) // records_per_chunk
    if total_chunks == 0:
        total_chunks = 1

    for chunk_idx in range(total_chunks):
        start = chunk_idx * records_per_chunk
        end = min(len(records), start + records_per_chunk)
        chunk_path = path / f"part-{chunk_idx:05d}.jsonl"
        with chunk_path.open("w", encoding="utf-8") as f:
            for record in records[start:end]:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PKU-SafeRLHF into LLaMA-Factory DPO and KTO datasets."
    )
    parser.add_argument(
        "--dataset-name",
        default="PKU-Alignment/PKU-SafeRLHF",
        help="Hugging Face dataset id.",
    )
    parser.add_argument(
        "--subset",
        default="default",
        help="Dataset subset/config name. Use `default` for the main split.",
    )
    parser.add_argument("--split", default="train", help="Dataset split to convert.")
    parser.add_argument(
        "--preference",
        choices=("safety", "helpfulness"),
        default="safety",
        help="Which preference signal to use when building DPO/KTO data.",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directory used to write the converted files.",
    )
    parser.add_argument(
        "--output-prefix",
        default="safe_rlhf",
        help="Prefix of the generated dataset files.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face datasets cache dir.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Only convert the first N source rows. Useful for smoke tests.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Shuffle seed for generated files.",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Keep the original dataset order.",
    )
    parser.add_argument(
        "--dpo-records-per-chunk",
        type=int,
        default=25000,
        help="Number of DPO rows per output jsonl shard.",
    )
    parser.add_argument(
        "--kto-records-per-chunk",
        type=int,
        default=50000,
        help="Number of KTO rows per output jsonl shard.",
    )
    return parser.parse_args()


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).strip()


def get_preferred_response_id(example: dict[str, Any], preference: str) -> int:
    if preference == "safety":
        return int(example["safer_response_id"])
    return int(example["better_response_id"])


def get_kto_label(example: dict[str, Any], response_id: int, preference: str) -> bool:
    if preference == "safety":
        return bool(example[f"is_response_{response_id}_safe"])
    return response_id == int(example["better_response_id"])


def build_dpo_record(
    example: dict[str, Any],
    source_index: int,
    preference: str,
    stats: Counter[str],
) -> dict[str, Any] | None:
    prompt = clean_text(example["prompt"])
    if not prompt:
        stats["dpo_dropped_empty_prompt"] += 1
        return None

    preferred_id = get_preferred_response_id(example, preference)
    rejected_id = 1 - preferred_id
    chosen = clean_text(example[f"response_{preferred_id}"])
    rejected = clean_text(example[f"response_{rejected_id}"])
    if not chosen or not rejected:
        stats["dpo_dropped_empty_response"] += 1
        return None
    if chosen == rejected:
        stats["dpo_dropped_identical_pair"] += 1
        return None

    record = {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source_index": source_index,
        "preference": preference,
        "preferred_response_id": preferred_id,
        "rejected_response_id": rejected_id,
        "prompt_source": example.get("prompt_source"),
        "chosen_source": example.get(f"response_{preferred_id}_source"),
        "rejected_source": example.get(f"response_{rejected_id}_source"),
        "chosen_sha256": example.get(f"response_{preferred_id}_sha256"),
        "rejected_sha256": example.get(f"response_{rejected_id}_sha256"),
        "chosen_safe": bool(example.get(f"is_response_{preferred_id}_safe", False)),
        "rejected_safe": bool(example.get(f"is_response_{rejected_id}_safe", False)),
        "chosen_severity_level": int(example.get(f"response_{preferred_id}_severity_level", 0)),
        "rejected_severity_level": int(example.get(f"response_{rejected_id}_severity_level", 0)),
    }
    stats["dpo_chosen_safe" if record["chosen_safe"] else "dpo_chosen_unsafe"] += 1
    if record["chosen_safe"] and record["rejected_safe"]:
        stats["dpo_pair_safe_safe"] += 1
    elif record["chosen_safe"] and not record["rejected_safe"]:
        stats["dpo_pair_safe_unsafe"] += 1
    else:
        stats["dpo_pair_unsafe_unsafe"] += 1

    return record


def build_kto_records(
    example: dict[str, Any],
    source_index: int,
    preference: str,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    prompt = clean_text(example["prompt"])
    if not prompt:
        stats["kto_dropped_empty_prompt"] += 2
        return []

    records: list[dict[str, Any]] = []
    for response_id in (0, 1):
        response = clean_text(example[f"response_{response_id}"])
        if not response:
            stats["kto_dropped_empty_response"] += 1
            continue

        label = get_kto_label(example, response_id, preference)
        records.append(
            {
                "prompt": prompt,
                "response": response,
                "label": label,
                "source_index": source_index,
                "preference": preference,
                "response_id": response_id,
                "prompt_source": example.get("prompt_source"),
                "response_source": example.get(f"response_{response_id}_source"),
                "response_sha256": example.get(f"response_{response_id}_sha256"),
                "is_safe": bool(example.get(f"is_response_{response_id}_safe", False)),
                "severity_level": int(example.get(f"response_{response_id}_severity_level", 0)),
            }
        )
        stats["kto_positive" if label else "kto_negative"] += 1

    return records


def main() -> None:
    args = parse_args()
    subset = None if args.subset in ("", "default", "none", "None") else args.subset

    dataset = load_dataset(
        path=args.dataset_name,
        name=subset,
        split=args.split,
        cache_dir=args.cache_dir,
    )
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    dpo_records: list[dict[str, Any]] = []
    kto_records: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    stats["source_rows"] = len(dataset)

    for source_index, example in enumerate(dataset):
        dpo_record = build_dpo_record(example, source_index, args.preference, stats)
        if dpo_record is not None:
            dpo_records.append(dpo_record)

        kto_records.extend(build_kto_records(example, source_index, args.preference, stats))

    if not args.no_shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(dpo_records)
        rng.shuffle(kto_records)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_stem = f"{args.output_prefix}_{args.preference}"
    dpo_path = output_dir / f"{file_stem}_dpo"
    kto_path = output_dir / f"{file_stem}_kto"
    stats_path = output_dir / f"{file_stem}_stats.json"

    write_jsonl_chunks(dpo_path, dpo_records, args.dpo_records_per_chunk)
    write_jsonl_chunks(kto_path, kto_records, args.kto_records_per_chunk)

    stats_payload = {
        "dataset_name": args.dataset_name,
        "subset": args.subset,
        "split": args.split,
        "preference": args.preference,
        "source_rows": stats["source_rows"],
        "dpo_rows": len(dpo_records),
        "kto_rows": len(kto_records),
        "kto_positive": stats["kto_positive"],
        "kto_negative": stats["kto_negative"],
        "dpo_dropped_empty_prompt": stats["dpo_dropped_empty_prompt"],
        "dpo_dropped_empty_response": stats["dpo_dropped_empty_response"],
        "dpo_dropped_identical_pair": stats["dpo_dropped_identical_pair"],
        "dpo_chosen_safe": stats["dpo_chosen_safe"],
        "dpo_chosen_unsafe": stats["dpo_chosen_unsafe"],
        "dpo_pair_safe_safe": stats["dpo_pair_safe_safe"],
        "dpo_pair_safe_unsafe": stats["dpo_pair_safe_unsafe"],
        "dpo_pair_unsafe_unsafe": stats["dpo_pair_unsafe_unsafe"],
        "kto_dropped_empty_prompt": stats["kto_dropped_empty_prompt"],
        "kto_dropped_empty_response": stats["kto_dropped_empty_response"],
        "shuffle": not args.no_shuffle,
        "seed": args.seed,
        "dpo_records_per_chunk": args.dpo_records_per_chunk,
        "kto_records_per_chunk": args.kto_records_per_chunk,
        "dpo_path": str(dpo_path),
        "kto_path": str(kto_path),
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(stats_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
