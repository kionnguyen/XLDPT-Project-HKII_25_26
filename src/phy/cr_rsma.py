from __future__ import annotations

import math
from dataclasses import dataclass

from src.phy.sic import Stream


@dataclass(frozen=True)
class AdmissionResult:
    admitted: bool
    threshold_w: float
    su_received_power_w: float
    reason: str


def pairwise_cr_rsma_admission(
    pu_received_power_w: float,
    su_received_power_w: float,
    su_rate_bps: float,
    pu_rate_bps: float,
    bandwidth_hz: float,
    noise_power_w: float,
) -> AdmissionResult:
    """Pairwise PU-SU CR-RSMA admission with explicit noise and bandwidth."""
    if su_rate_bps <= 0:
        return AdmissionResult(True, 0.0, su_received_power_w, "no_su_rate")
    if bandwidth_hz <= 0 or noise_power_w <= 0:
        raise ValueError("bandwidth_hz and noise_power_w must be positive")

    su_individual = (2 ** (su_rate_bps / bandwidth_hz) - 1.0) * noise_power_w
    sum_rate = (2 ** ((su_rate_bps + pu_rate_bps) / bandwidth_hz) - 1.0) * noise_power_w
    sum_rate_minus_pu = sum_rate - pu_received_power_w
    threshold = max(su_individual, sum_rate_minus_pu)
    admitted = su_received_power_w > threshold
    reason = "admitted" if admitted else "below_pairwise_threshold"
    return AdmissionResult(admitted, threshold, su_received_power_w, reason)


@dataclass(frozen=True)
class RateSplit:
    common_bps: float
    private_bps: float
    common_fraction: float

    @property
    def total_bps(self) -> float:
        return self.common_bps + self.private_bps


def split_rate(total_rate_bps: float, common_fraction: float) -> RateSplit:
    common_fraction = min(max(common_fraction, 0.0), 1.0)
    common = total_rate_bps * common_fraction
    return RateSplit(
        common_bps=common,
        private_bps=total_rate_bps - common,
        common_fraction=common_fraction,
    )


def build_rsma_streams(
    received_powers_w: dict[str, float],
    user_rates_bps: dict[str, float],
    split_fractions: dict[str, float],
    common_power_fraction: float,
) -> tuple[dict[str, Stream], dict[str, RateSplit]]:
    """Build PU, SU common, and SU private streams for SIC enumeration."""
    streams: dict[str, Stream] = {}
    splits: dict[str, RateSplit] = {}

    if user_rates_bps.get("pu", 0.0) > 0:
        streams["pu"] = Stream(
            name="pu",
            user="pu",
            received_power_w=received_powers_w.get("pu", 0.0),
            rate_bps=user_rates_bps["pu"],
        )

    common_power_fraction = min(max(common_power_fraction, 0.0), 1.0)
    for user in ("su1", "su2"):
        total_rate = user_rates_bps.get(user, 0.0)
        if total_rate <= 0:
            splits[user] = split_rate(0.0, 0.0)
            continue
        split = split_rate(total_rate, split_fractions.get(user, 0.0))
        splits[user] = split
        power = received_powers_w.get(user, 0.0)

        if split.common_bps > 0:
            streams[f"{user}_common"] = Stream(
                name=f"{user}_common",
                user=user,
                received_power_w=power * common_power_fraction,
                rate_bps=split.common_bps,
            )
        if split.private_bps > 0:
            streams[f"{user}_private"] = Stream(
                name=f"{user}_private",
                user=user,
                received_power_w=power * (1.0 - common_power_fraction if split.common_bps > 0 else 1.0),
                rate_bps=split.private_bps,
            )

    return streams, splits


def build_noma_streams(
    received_powers_w: dict[str, float],
    user_rates_bps: dict[str, float],
) -> dict[str, Stream]:
    streams: dict[str, Stream] = {}
    for user in ("pu", "su1", "su2"):
        if user_rates_bps.get(user, 0.0) > 0:
            streams[user] = Stream(
                name=user,
                user=user,
                received_power_w=received_powers_w.get(user, 0.0),
                rate_bps=user_rates_bps[user],
            )
    return streams


def received_power_sort_order(streams: dict[str, Stream]) -> tuple[str, ...]:
    return tuple(
        name
        for name, _stream in sorted(
            streams.items(),
            key=lambda item: (-item[1].received_power_w, item[0]),
        )
    )


def split_label(split: RateSplit) -> str:
    if math.isclose(split.total_bps, 0.0):
        return "0.00/0.00"
    return f"{split.common_fraction:.2f}/{1.0 - split.common_fraction:.2f}"
