#!/usr/bin/env python3
"""Pure statistics shared by the audits.

No model, no cache, no benchmark files: the paired bootstrap interval used by
every `audit_*.py` script, plus token splitting for depth chains and the
drift-row summary used by `qformer_drift_eval.py` and
`calibrate/qformer/audit_qformer_series.py`.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Mapping, Sequence


DEPTHS = (1, 2, 4, 6, 10, 20)
# MemoryA is the single-pass memory (the Table 1 Gold memory), so it has depth 1
# only; MemoryB is the repeated-compression curve over DEPTHS.
MODE_DEPTHS = {"MemoryA": (1,), "MemoryB": DEPTHS}
NLL_CONDITIONS = (
    "FullRawWindow",
    "RecentOnly",
    "BudgetTokenRecent",
    "MismatchMemory",
)
BEHAVIOR_KEYS = (
    "tool_name_exact",
    "tool_call_validity",
    "argument_key_f1",
    "token_f1",
    "exact_match",
)


def split_token_ids(token_ids: Sequence[int], segments: int) -> list[list[int]]:
    """Cut a token row into ``segments`` contiguous, nearly equal pieces.

    Empty pieces are kept (a history shorter than ``segments`` cannot fill
    every piece) so the caller can see the realized depth. The cut is by
    token count, not by Unit count: Unit-count grouping cannot realize n=20
    on a history that only has a handful of Units, and Unit-count grouping
    is less faithful than a token trigger.
    """
    if segments < 1:
        raise ValueError(f"segments must be >= 1, got {segments}")
    tokens = [int(token) for token in token_ids]
    if segments == 1:
        return [tokens]
    bounds = [round(index * len(tokens) / segments) for index in range(segments + 1)]
    return [tokens[bounds[index] : bounds[index + 1]] for index in range(segments)]


def relative_nll_degradation(
    nll_n: float, nll_1: float, nll_recent: float
) -> float | None:
    """``(NLL(M_n) - NLL(M_1)) / (NLL(RecentOnly) - NLL(M_1))``.

    0 means the rewritten memory still matches the n=1 readout. 1 means it
    has fallen all the way to the no-memory floor. ``None`` when the floor
    and the n=1 memory are the same number, so the ratio is undefined.
    """
    denominator = float(nll_recent) - float(nll_1)
    if abs(denominator) < 1e-12:
        return None
    return (float(nll_n) - float(nll_1)) / denominator


def relative_drop(value_1: float, value_n: float) -> float | None:
    """Fractional drop from n=1 to n. Positive means the metric got worse."""
    base = float(value_1)
    if abs(base) < 1e-12:
        return None
    return (base - float(value_n)) / base


def paired_bootstrap_ci(
    differences: Sequence[float],
    *,
    seed: int = 42,
    n_boot: int = 10000,
    alpha: float = 0.05,
) -> dict[str, float | bool | int | None]:
    """Percentile CI of the mean of paired differences.

    ``differences`` is already paired (memory minus baseline, one number per
    sample). An empty input is not a confidence interval.
    """
    values = [float(item) for item in differences]
    if not values:
        return {
            "n": 0,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "excludes_zero": False,
        }
    mean = math.fsum(values) / len(values)  # exact; same on every Python version
    if len(values) == 1:
        return {
            "n": 1,
            "mean": mean,
            "ci_low": mean,
            "ci_high": mean,
            "excludes_zero": mean != 0.0,
        }
    rng = random.Random(seed)
    width = len(values)
    means = []
    for _ in range(n_boot):
        draw = 0.0
        for _index in range(width):
            draw += values[rng.randrange(width)]
        means.append(draw / width)
    means.sort()
    low_index = int((alpha / 2) * (n_boot - 1))
    high_index = int((1 - alpha / 2) * (n_boot - 1))
    low = means[low_index]
    high = means[high_index]
    return {
        "n": width,
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def _mean(values: Iterable[float]) -> float | None:
    rows = [float(item) for item in values]
    if not rows:
        return None
    return math.fsum(rows) / len(rows)


def _better(ci: Mapping[str, object], *, lower_is_better: bool) -> bool:
    mean = ci.get("mean")
    if mean is None or not ci.get("excludes_zero"):
        return False
    return float(mean) < 0.0 if lower_is_better else float(mean) > 0.0


def readout_guard_decision(
    *,
    nll_vs_recent: Mapping[str, object],
    nll_vs_mismatch: Mapping[str, object],
    tool_vs_recent: Mapping[str, object],
    tool_vs_mismatch: Mapping[str, object],
    f1_vs_recent: Mapping[str, object],
    f1_vs_mismatch: Mapping[str, object],
) -> dict[str, object]:
    """Pre-registered n=1 readout guard.

    Memory must beat both RecentOnly and MismatchMemory on NLL, and beat both
    of them on ``tool_name_exact`` or on ``token_f1``. Failing to separate
    from MismatchMemory is the content-binding failure: the vector is then
    indistinguishable from a swapped prefix.
    """
    nll_recent = _better(nll_vs_recent, lower_is_better=True)
    nll_mismatch = _better(nll_vs_mismatch, lower_is_better=True)
    tool_recent = _better(tool_vs_recent, lower_is_better=False)
    tool_mismatch = _better(tool_vs_mismatch, lower_is_better=False)
    f1_recent = _better(f1_vs_recent, lower_is_better=False)
    f1_mismatch = _better(f1_vs_mismatch, lower_is_better=False)
    discrete_recent = tool_recent or f1_recent
    discrete_mismatch = tool_mismatch or f1_mismatch
    content_bound = bool(nll_mismatch and discrete_mismatch)
    passed = bool(nll_recent and nll_mismatch and discrete_recent and discrete_mismatch)
    if not content_bound:
        verdict = "fail_no_content_binding"
    elif passed:
        verdict = "pass"
    else:
        verdict = "fail_recent_control"
    return {
        "verdict": verdict,
        "passed": passed,
        "content_bound": content_bound,
        "stop_further_training": not content_bound,
        "nll_beats_recent": nll_recent,
        "nll_beats_mismatch": nll_mismatch,
        "discrete_beats_recent": discrete_recent,
        "discrete_beats_mismatch": discrete_mismatch,
        "tool_name_exact_beats_recent": tool_recent,
        "tool_name_exact_beats_mismatch": tool_mismatch,
        "token_f1_beats_recent": f1_recent,
        "token_f1_beats_mismatch": f1_mismatch,
    }


def _condition_nll(row: Mapping[str, object], condition: str) -> float | None:
    block = row.get("conditions")
    if not isinstance(block, Mapping):
        return None
    item = block.get(condition)
    if not isinstance(item, Mapping) or item.get("nll") is None:
        return None
    return float(item["nll"])


def _memory_block(row: Mapping[str, object], mode: str, depth: int) -> Mapping[str, object] | None:
    block = row.get("conditions")
    if not isinstance(block, Mapping):
        return None
    modes = block.get(mode)
    if not isinstance(modes, Mapping):
        return None
    item = modes.get(str(depth))
    if not isinstance(item, Mapping):
        item = modes.get(depth)
    return item if isinstance(item, Mapping) else None


def _behavior_value(block: Mapping[str, object] | None, key: str) -> float | None:
    if not isinstance(block, Mapping):
        return None
    behavior = block.get("behavior")
    if not isinstance(behavior, Mapping) or behavior.get(key) is None:
        return None
    return float(behavior[key])


def summarize_drift_rows(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate per-sample drift records into the pre-registered table."""
    summary: dict[str, object] = {"n_samples": len(rows), "conditions": {}, "memory": {}}
    conditions: dict[str, object] = {}
    for name in NLL_CONDITIONS:
        nlls = [value for value in (_condition_nll(row, name) for row in rows) if value is not None]
        behavior: dict[str, float | None] = {}
        for key in BEHAVIOR_KEYS:
            values = []
            for row in rows:
                block = row.get("conditions")
                item = block.get(name) if isinstance(block, Mapping) else None
                value = _behavior_value(item if isinstance(item, Mapping) else None, key)
                if value is not None:
                    values.append(value)
            behavior[key] = _mean(values)
        conditions[name] = {"n": len(nlls), "nll": _mean(nlls), "behavior": behavior}
    summary["conditions"] = conditions

    memory: dict[str, object] = {}
    for mode, depths in MODE_DEPTHS.items():
        by_depth: dict[str, object] = {}
        for depth in depths:
            blocks = []
            for row in rows:
                item = _memory_block(row, mode, depth)
                if item is not None and item.get("nll") is not None:
                    blocks.append(item)
            behavior = {}
            for key in BEHAVIOR_KEYS:
                behavior[key] = _mean(
                    value
                    for value in (_behavior_value(item, key) for item in blocks)
                    if value is not None
                )
            by_depth[str(depth)] = {
                "n": len(blocks),
                "nll": _mean(float(item["nll"]) for item in blocks),
                "cos_prev": _mean(
                    float(item["cos_prev"]) for item in blocks if item.get("cos_prev") is not None
                ),
                "cos_m1": _mean(
                    float(item["cos_m1"]) for item in blocks if item.get("cos_m1") is not None
                ),
                "l2": _mean(float(item["l2"]) for item in blocks if item.get("l2") is not None),
                "l2_drift_m1": _mean(
                    float(item["l2_drift_m1"])
                    for item in blocks
                    if item.get("l2_drift_m1") is not None
                ),
                "behavior": behavior,
            }
        memory[mode] = by_depth
    summary["memory"] = memory

    def paired(mode: str, depth: int, baseline: str, *, field: str) -> list[float]:
        diffs = []
        for row in rows:
            if field == "nll":
                left = _memory_block(row, mode, depth)
                left_value = None if left is None or left.get("nll") is None else float(left["nll"])
                right_value = _condition_nll(row, baseline)
            else:
                left_value = _behavior_value(_memory_block(row, mode, depth), field)
                block = row.get("conditions")
                item = block.get(baseline) if isinstance(block, Mapping) else None
                right_value = _behavior_value(item if isinstance(item, Mapping) else None, field)
            if left_value is None or right_value is None:
                continue
            diffs.append(left_value - right_value)
        return diffs

    guard_inputs = {}
    for label, field, baseline in (
        ("nll_vs_recent", "nll", "RecentOnly"),
        ("nll_vs_mismatch", "nll", "MismatchMemory"),
        ("tool_vs_recent", "tool_name_exact", "RecentOnly"),
        ("tool_vs_mismatch", "tool_name_exact", "MismatchMemory"),
        ("f1_vs_recent", "token_f1", "RecentOnly"),
        ("f1_vs_mismatch", "token_f1", "MismatchMemory"),
    ):
        guard_inputs[label] = paired_bootstrap_ci(paired("MemoryA", 1, baseline, field=field))
    summary["readout_guard_inputs"] = guard_inputs
    summary["readout_guard"] = readout_guard_decision(
        nll_vs_recent=guard_inputs["nll_vs_recent"],
        nll_vs_mismatch=guard_inputs["nll_vs_mismatch"],
        tool_vs_recent=guard_inputs["tool_vs_recent"],
        tool_vs_mismatch=guard_inputs["tool_vs_mismatch"],
        f1_vs_recent=guard_inputs["f1_vs_recent"],
        f1_vs_mismatch=guard_inputs["f1_vs_mismatch"],
    )

    drift: dict[str, object] = {}
    for mode, depths in MODE_DEPTHS.items():
        mode_drift = {}
        for depth in depths:
            nll_n = memory[mode][str(depth)]["nll"]  # type: ignore[index]
            nll_1 = memory[mode]["1"]["nll"]  # type: ignore[index]
            recent = conditions["RecentOnly"]["nll"]  # type: ignore[index]
            ratio = None
            if nll_n is not None and nll_1 is not None and recent is not None:
                ratio = relative_nll_degradation(float(nll_n), float(nll_1), float(recent))
            behavior_drop = {}
            for key in ("tool_name_exact", "token_f1"):
                value_n = memory[mode][str(depth)]["behavior"][key]  # type: ignore[index]
                value_1 = memory[mode]["1"]["behavior"][key]  # type: ignore[index]
                behavior_drop[key] = (
                    None
                    if value_n is None or value_1 is None
                    else relative_drop(float(value_1), float(value_n))
                )
            mode_drift[str(depth)] = {
                "relative_nll_degradation": ratio,
                "behavior_relative_drop": behavior_drop,
            }
        drift[mode] = mode_drift
    summary["drift"] = drift

    full = conditions["FullRawWindow"]["nll"]  # type: ignore[index]
    gaps = {}
    for mode, depths in MODE_DEPTHS.items():
        gaps[mode] = {}
        for depth in depths:
            nll = memory[mode][str(depth)]["nll"]  # type: ignore[index]
            gaps[mode][str(depth)] = (
                None if nll is None or full is None else float(nll) - float(full)
            )
    summary["gap_vs_full"] = gaps
    return summary
