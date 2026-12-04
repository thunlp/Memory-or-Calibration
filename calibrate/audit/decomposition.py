"""Canonical decomposition and partner-selection helpers."""

from __future__ import annotations

from collections.abc import Sequence


def org_key(instance_id: str) -> str:
    text = str(instance_id)
    if text.startswith("instance_"):
        text = text[len("instance_"):]
    return text.split("__")[0]


def decompose(recent: float, gold: float, mismatch: float) -> dict[str, float]:
    """Return the three paper quantities (all positive = good for the arm)."""
    return {
        "delta_total": float(recent) - float(gold),
        "delta_calib": float(recent) - float(mismatch),
        "delta_content": float(mismatch) - float(gold),
    }


def identity_residual(recent: float, gold: float, mismatch: float) -> float:
    d = decompose(recent, gold, mismatch)
    return d["delta_total"] - d["delta_calib"] - d["delta_content"]


def choose_partner(index: int, group_ids: Sequence[str]) -> int | None:
    """Ring-scan forward until a different group is found.

    This is the historical `choose_partner` rule used for the non-stratified
    audits.  The drift-donor convention instead reads
    `conditions.MismatchMemory.mismatch_partner_sample` from
    `donor_drift/samples.jsonl`.
    """
    if len(group_ids) < 2:
        return None
    for shift in range(1, len(group_ids)):
        partner = (index + shift) % len(group_ids)
        if group_ids[partner] != group_ids[index]:
            return partner
    return None
