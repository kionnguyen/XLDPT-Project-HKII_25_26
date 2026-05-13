from __future__ import annotations

import math
import random
from dataclasses import dataclass

from src.phy.capacity import linear_to_db


@dataclass(frozen=True)
class ChannelState:
    t: int
    gains_abs2: dict[str, float]
    distances_m: dict[str, float]

    def received_powers(self, transmit_powers_w: dict[str, float]) -> dict[str, float]:
        return {
            user: transmit_powers_w.get(user, 0.0) * gain
            for user, gain in self.gains_abs2.items()
        }

    def snr_db(self, transmit_powers_w: dict[str, float], noise_power_w: float) -> dict[str, float]:
        received = self.received_powers(transmit_powers_w)
        return {
            user: linear_to_db(power / noise_power_w) if noise_power_w > 0 else float("inf")
            for user, power in received.items()
        }


def pathloss_gain(distance_m: float, exponent: float, reference_distance_m: float = 1.0) -> float:
    if distance_m <= 0:
        raise ValueError("distance_m must be positive")
    return (reference_distance_m / distance_m) ** exponent


def rayleigh_power_gain(rng: random.Random) -> float:
    """Return |h|^2 for unit-mean Rayleigh fading."""
    return rng.expovariate(1.0)


def generate_rayleigh_slots(
    time_slots: int,
    distances_m: list[float],
    pathloss_exponent: float,
    seed: int,
) -> list[ChannelState]:
    if len(distances_m) != 3:
        raise ValueError("distances_m must contain [PU, SU1, SU2]")

    rng = random.Random(seed)
    names = ["pu", "su1", "su2"]
    distance_map = dict(zip(names, distances_m, strict=True))
    large_scale = {
        name: pathloss_gain(distance, pathloss_exponent)
        for name, distance in distance_map.items()
    }

    slots: list[ChannelState] = []
    for t in range(time_slots):
        gains = {
            name: large_scale[name] * rayleigh_power_gain(rng)
            for name in names
        }
        slots.append(ChannelState(t=t, gains_abs2=gains, distances_m=distance_map))
    return slots
