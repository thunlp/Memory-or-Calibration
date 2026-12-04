#!/usr/bin/env python3
"""Export a compact data index from a local schema-v4 SWE cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results/tables/swe_windows_index.jsonl",
    )
    args = parser.parse_args()
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for split in ("train", "val", "test"):
            for row in payload["samples"][split]:
                old_n = int(row["old_token_count"])
                recent_n = int(row["recent_token_count"])
                target_n = int(row["target_token_count"])
                record = {
                    "split": split,
                    "sample_id": str(row["sample_id"]),
                    "group_id": str(row["instance_id"]),
                    "trajectory_file": Path(str(row.get("trajectory", ""))).name,
                    "target_unit_id": str(row["target_unit_id"]),
                    "old_tokens": old_n,
                    "recent_tokens": recent_n,
                    "target_tokens": target_n,
                    "old_span": [0, old_n],
                    "recent_span": [old_n, old_n + recent_n],
                    "target_span": [old_n + recent_n, old_n + recent_n + target_n],
                    "full_raw_tokens": int(row["full_raw_ids"].numel()),
                    "full_raw_span": [0, int(row["full_raw_ids"].numel())],
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    manifest = {
        "cache_file": Path(args.cache).name,
        "cache_sha256": hashlib.sha256(Path(args.cache).read_bytes()).hexdigest(),
        "fingerprint": {
            key: payload["fingerprint"].get(key)
            for key in (
                "schema_version",
                "format",
                "old_tokens",
                "recent_tokens",
                "memory_tokens",
                "target_tokens",
                "max_samples",
                "max_val_samples",
                "max_test_samples",
                "per_trajectory_cap",
                "split_group",
                "window_policy",
                "tokenizer_fingerprint",
                "source_fingerprint",
            )
        },
        "counts": {s: len(payload["samples"][s]) for s in ("train", "val", "test")},
        "index": str(args.out),
    }
    try:
        index_name = str(args.out.resolve().relative_to(ROOT))
    except ValueError:
        index_name = args.out.name
    manifest["index"] = index_name
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(manifest_path)


if __name__ == "__main__":
    main()
