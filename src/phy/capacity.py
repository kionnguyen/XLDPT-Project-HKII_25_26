from __future__ import annotations

import itertools
import math
from dataclasses import dataclass


def dbm_to_watts(dbm: float) -> float:
    return 10 ** ((dbm - 30.0) / 10.0)


def watts_to_dbm(watts: float) -> float:
    if watts <= 0:
        return float("-inf")
    return 10.0 * math.log10(watts) + 30.0


def db_to_linear(db_value: float) -> float:
    return 10 ** (db_value / 10.0)


def linear_to_db(value: float) -> float:
    if value <= 0:
        return float("-inf")
    return 10.0 * math.log10(value)


def noise_density_dbm_hz_to_watts_hz(dbm_hz: float) -> float:
    return dbm_to_watts(dbm_hz)


def noise_power_watts(
    noise_density_dbm_hz: float,
    bandwidth_hz: float,
    noise_figure_db: float = 0.0,
) -> float:
    return (
        noise_density_dbm_hz_to_watts_hz(noise_density_dbm_hz)
        * bandwidth_hz
        * db_to_linear(noise_figure_db)
    )


def shannon_capacity_bps(
    bandwidth_hz: float,
    signal_power_w: float,
    noise_power_w: float,
    interference_power_w: float = 0.0,
) -> float:
    denom = noise_power_w + interference_power_w
    if bandwidth_hz <= 0 or signal_power_w <= 0 or denom <= 0:
        return 0.0
    return bandwidth_hz * math.log2(1.0 + signal_power_w / denom)


@dataclass(frozen=True)
class CapacityCheck:
    feasible: bool
    violations: list[str]
    subset_capacities_bps: dict[str, float]


def check_mac_capacity(
    rates_bps: dict[str, float],
    received_powers_w: dict[str, float],
    bandwidth_hz: float,
    noise_power_w: float,
    tolerance_bps: float = 1e-6,
) -> CapacityCheck:
    """Check Gaussian uplink MAC subset constraints for active users."""
    active = [name for name, rate in rates_bps.items() if rate > 0]
    violations: list[str] = []
    subset_caps: dict[str, float] = {}

    for size in range(1, len(active) + 1):
        for subset in itertools.combinations(active, size):
            key = "+".join(subset)
            sum_rate = sum(rates_bps[user] for user in subset)
            sum_signal = sum(received_powers_w[user] for user in subset)
            cap = shannon_capacity_bps(bandwidth_hz, sum_signal, noise_power_w)
            subset_caps[key] = cap
            if sum_rate > cap + tolerance_bps:
                violations.append(
                    f"{key}: requested={sum_rate:.3f}, capacity={cap:.3f}"
                )

    return CapacityCheck(
        feasible=not violations,
        violations=violations,
        subset_capacities_bps=subset_caps,
    )
