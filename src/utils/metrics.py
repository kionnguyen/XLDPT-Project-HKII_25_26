from __future__ import annotations

import statistics


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    pct = min(max(pct, 0.0), 100.0)
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def ratio_true(values: list[bool]) -> float:
    return sum(1 for item in values if item) / len(values) if values else 0.0
