"""Paired bootstrap utilities used by every result table in this repository.

All public intervals use 10,000 paired resamples with seed 42 and report the
2.5% / 97.5% percentiles.  Ratio intervals reuse the same draw, i.e. they are
the interval of sum(numerator)/sum(denominator), not an average of per-sample
ratios.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 42


def percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("empty sample")
    return sorted_values[int(q * (len(sorted_values) - 1))]


def paired_bootstrap_ci(
    values: Iterable[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bootstrap the mean of a paired quantity."""
    xs = [float(v) for v in values]
    if not xs:
        return {"n": 0, "mean": None, "ci95": None}
    rng = random.Random(seed)
    n = len(xs)
    draws = sorted(
        sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return {
        "n": n,
        "mean": sum(xs) / n,
        "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)],
    }


def paired_difference(
    left: Iterable[float],
    right: Iterable[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    a, b = [float(v) for v in left], [float(v) for v in right]
    if len(a) != len(b):
        raise ValueError("paired arrays differ in length")
    return paired_bootstrap_ci((x - y for x, y in zip(a, b)), n_boot=n_boot, seed=seed)


def ratio_bootstrap_ci(
    numerator: Iterable[float],
    denominator: Iterable[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bootstrap sum(numerator)/sum(denominator) on shared paired draws."""
    num, den = [float(v) for v in numerator], [float(v) for v in denominator]
    if len(num) != len(den):
        raise ValueError("paired arrays differ in length")
    rng = random.Random(seed)
    n = len(num)
    draws = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        if abs(d) > 1e-12:
            draws.append(sum(num[i] for i in idx) / d)
    draws.sort()
    return {
        "n": n,
        "n_defined": len(draws),
        "mean": sum(num) / sum(den) if abs(sum(den)) > 1e-12 else None,
        "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)] if draws else None,
    }


def cluster_bootstrap_ci(
    values_by_cluster: dict[str, Sequence[float]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Resample whole clusters, retaining all windows inside each cluster."""
    clusters = sorted(values_by_cluster)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        vals = [float(v) for c in picked for v in values_by_cluster[c]]
        draws.append(sum(vals) / len(vals))
    draws.sort()
    flat = [float(v) for c in clusters for v in values_by_cluster[c]]
    return {
        "n": len(flat),
        "n_clusters": len(clusters),
        "mean": sum(flat) / len(flat),
        "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)],
    }
