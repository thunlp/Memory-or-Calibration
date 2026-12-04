"""Audit how much Unit-aligned old history a trajectory corpus can supply.

Sample eligibility in :func:`unit_data.render_unit_windows` is monotone in the
old budget, so raising ``old_tokens`` never rejects a candidate.  The question
that decides whether a compression ratio is real is different: how many old
tokens a contiguous, Unit-aligned window actually *reaches*.  The 16K schema-v4
cache averaged roughly 12.5K old tokens rather than 16384, so a nominal budget
must never be reported as an achieved compression ratio.

This script measures achieved old-window size per candidate target.  The fast
path tokenizes each Unit once and combines lengths, which is approximate
because chat-template overhead is not perfectly additive.  ``--exact-files``
re-renders a subsample through ``render_unit_windows`` so the approximation can
be calibrated before any cache is built.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unit_data as ud


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--trajectory-glob", required=True, action="append")
    parser.add_argument("--label", action="append", default=None)
    parser.add_argument("--max-files", type=int, default=120)
    parser.add_argument("--max-targets-per-file", type=int, default=8)
    parser.add_argument(
        "--old-tokens",
        type=int,
        nargs="+",
        default=[2048, 8192, 16384, 32768, 65536],
    )
    parser.add_argument("--recent-tokens", type=int, default=1024)
    parser.add_argument("--target-tokens", type=int, default=256)
    parser.add_argument("--memory-tokens", type=int, default=256)
    parser.add_argument("--reasoning-mode", choices=ud.REASONING_MODES, default="drop")
    parser.add_argument("--resolved-only", action="store_true")
    parser.add_argument("--exact-files", type=int, default=4)
    parser.add_argument("--exact-old-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def load_tokenizer(model_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def quantile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return float(ordered[index])


def unit_token_lengths(
    tokenizer: Any, units: Sequence[ud.TextUnit]
) -> tuple[list[int], list[int], list[int]]:
    """Return per-Unit complete, pending-input, and assistant-target lengths."""

    complete: list[int] = []
    pending: list[int] = []
    target: list[int] = []
    for unit in units:
        complete.append(
            len(ud._render_messages(tokenizer, unit.all_messages(), add_generation_prompt=False))
        )
        pending.append(
            len(ud._render_messages(tokenizer, unit.input_messages, add_generation_prompt=True))
        )
        _, target_ids = ud._render_complete_target(
            tokenizer, unit.input_messages, unit.output_messages[0]
        )
        target.append(len(target_ids))
    return complete, pending, target


def audit_trajectory(
    complete: Sequence[int],
    pending: Sequence[int],
    target: Sequence[int],
    target_indices: Sequence[int],
    *,
    old_budgets: Sequence[int],
    recent_tokens: int,
    target_tokens: int,
) -> dict[int, list[dict[str, int]]]:
    """Approximate achieved window sizes for each requested old budget."""

    results: dict[int, list[dict[str, int]]] = {budget: [] for budget in old_budgets}
    for target_index in target_indices:
        if pending[target_index] > recent_tokens:
            continue
        if not target[target_index] or target[target_index] > target_tokens:
            continue
        recent_total = pending[target_index]
        recent_start = target_index
        for index in range(target_index - 1, -1, -1):
            if recent_total + complete[index] > recent_tokens:
                break
            recent_total += complete[index]
            recent_start = index
        available = sum(complete[:recent_start])
        for budget in old_budgets:
            old_total = 0
            old_units = 0
            for index in range(recent_start - 1, -1, -1):
                if old_total + complete[index] > budget:
                    break
                old_total += complete[index]
                old_units += 1
            if old_total <= 0:
                continue
            results[budget].append(
                {
                    "achieved_old": old_total,
                    "old_units": old_units,
                    "recent_units": target_index - recent_start,
                    "available_old": available,
                }
            )
    return results


def summarize(
    records: Sequence[dict[str, int]],
    trajectories: int,
    covered: int,
    budget: int,
) -> dict[str, Any]:
    achieved = [float(record["achieved_old"]) for record in records]
    available = [float(record["available_old"]) for record in records]
    return {
        "old_tokens_budget": budget,
        "eligible_candidates": len(records),
        "trajectories_with_candidate": covered,
        "trajectories_scanned": trajectories,
        "achieved_old_mean": round(sum(achieved) / len(achieved), 1) if achieved else 0.0,
        "achieved_old_p50": quantile(achieved, 0.5),
        "achieved_old_p90": quantile(achieved, 0.9),
        "achieved_fill_ratio_mean": (
            round(sum(achieved) / (len(achieved) * budget), 4) if achieved else 0.0
        ),
        "frac_at_least_90pct_budget": (
            round(sum(1 for value in achieved if value >= 0.9 * budget) / len(achieved), 4)
            if achieved
            else 0.0
        ),
        "available_old_p50": quantile(available, 0.5),
        "old_units_mean": (
            round(sum(record["old_units"] for record in records) / len(records), 2)
            if records
            else 0.0
        ),
    }


def audit_source(
    tokenizer: Any,
    pattern: str,
    label: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    files = sorted(path for path in glob.glob(pattern, recursive=True) if Path(path).name != "manifest.json")
    if not files:
        raise RuntimeError(f"no trajectory files matched: {pattern}")
    total_files = len(files)
    if args.resolved_only:
        files = [path for path in files if ud._is_resolved(ud._scan_trajectory_header(path))]
    resolved_files = len(files)
    rng = random.Random(args.seed)
    if len(files) > args.max_files:
        files = rng.sample(files, args.max_files)
    files.sort()

    per_budget: dict[int, list[dict[str, int]]] = {budget: [] for budget in args.old_tokens}
    covered: Counter[int] = Counter()
    scanned = 0
    errors = 0
    query_ids: set[str] = set()
    unit_counts: list[int] = []
    for path in files:
        instance_id = Path(path).stem
        try:
            trajectory = ud._load_trajectory(
                path, instance_id, reasoning_mode=args.reasoning_mode
            )
        except Exception:
            errors += 1
            continue
        units = trajectory.units
        if len(units) < 2:
            continue
        scanned += 1
        unit_counts.append(len(units))
        query_ids.add(str(ud._scan_trajectory_header(path).get("query_id") or instance_id))
        complete, pending, target = unit_token_lengths(tokenizer, units)
        indices = list(range(len(units)))
        random.Random(ud.stable_sample_seed(args.seed, "audit", instance_id)).shuffle(indices)
        indices = sorted(indices[: args.max_targets_per_file])
        results = audit_trajectory(
            complete,
            pending,
            target,
            indices,
            old_budgets=args.old_tokens,
            recent_tokens=args.recent_tokens,
            target_tokens=args.target_tokens,
        )
        for budget, records in results.items():
            if records:
                covered[budget] += 1
            per_budget[budget].extend(records)

    summary = {
        "label": label,
        "trajectory_glob": pattern,
        "files_matched": total_files,
        "files_after_resolved_filter": resolved_files,
        "files_scanned": scanned,
        "load_errors": errors,
        "unique_query_ids": len(query_ids),
        "units_per_trajectory_p50": quantile([float(x) for x in unit_counts], 0.5),
        "units_per_trajectory_p90": quantile([float(x) for x in unit_counts], 0.9),
        "budgets": [
            summarize(per_budget[budget], scanned, covered[budget], budget)
            for budget in args.old_tokens
        ],
    }
    summary["exact_calibration"] = exact_calibration(tokenizer, files, args)
    return summary


def exact_calibration(
    tokenizer: Any,
    files: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Re-render a subsample through the real window builder."""

    if args.exact_files <= 0:
        return {"files": 0}
    achieved: list[float] = []
    rejected = 0
    for path in list(files)[: args.exact_files]:
        instance_id = Path(path).stem
        try:
            trajectory = ud._load_trajectory(
                path, instance_id, reasoning_mode=args.reasoning_mode
            )
        except Exception:
            continue
        units = trajectory.units
        if len(units) < 2:
            continue
        for target_index in (len(units) - 1, len(units) // 2):
            rendered = ud.render_unit_windows(
                tokenizer,
                units,
                target_index,
                args.exact_old_tokens,
                args.recent_tokens,
                args.target_tokens,
                args.memory_tokens,
            )
            if rendered is None:
                rejected += 1
                continue
            achieved.append(float(rendered["actual_tokens"]["old"]))
    return {
        "files": min(args.exact_files, len(files)),
        "old_tokens_budget": args.exact_old_tokens,
        "rendered": len(achieved),
        "rejected": rejected,
        "achieved_old_mean": round(sum(achieved) / len(achieved), 1) if achieved else 0.0,
        "achieved_old_p50": quantile(achieved, 0.5),
    }


def main() -> None:
    args = parse_args()
    labels = args.label or []
    tokenizer = load_tokenizer(args.model_path)
    report: dict[str, Any] = {
        "model_path": args.model_path,
        "recent_tokens": args.recent_tokens,
        "target_tokens": args.target_tokens,
        "memory_tokens": args.memory_tokens,
        "reasoning_mode": args.reasoning_mode,
        "resolved_only": bool(args.resolved_only),
        "max_files": args.max_files,
        "max_targets_per_file": args.max_targets_per_file,
        "seed": args.seed,
        "sources": [],
    }
    for index, pattern in enumerate(args.trajectory_glob):
        label = labels[index] if index < len(labels) else f"source{index}"
        report["sources"].append(audit_source(tokenizer, pattern, label, args))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
