from __future__ import annotations

import itertools
from dataclasses import dataclass

from src.phy.capacity import shannon_capacity_bps


@dataclass(frozen=True)
class Stream:
    name: str
    user: str
    received_power_w: float
    rate_bps: float


@dataclass(frozen=True)
class SicStep:
    stream: str
    sinr: float
    capacity_bps: float
    requested_rate_bps: float
    success: bool
    interference_w: float
    residual_interference_w: float = 0.0

    @property
    def margin_bps(self) -> float:
        return self.capacity_bps - self.requested_rate_bps


@dataclass(frozen=True)
class SicResult:
    success: bool
    order: tuple[str, ...]
    steps: list[SicStep]
    failed_streams: list[str]

    def decoded_users(self) -> set[str]:
        return {step.stream for step in self.steps if step.success}


def all_decode_orders(stream_names: list[str]) -> list[tuple[str, ...]]:
    return list(itertools.permutations(stream_names))


def decode_sic(
    streams: dict[str, Stream],
    decode_order: tuple[str, ...],
    bandwidth_hz: float,
    noise_power_w: float,
    fail_policy: str = "stop",
    tolerance_bps: float = 1e-6,
    residual_sic_fraction: float = 0.0,
) -> SicResult:
    if set(streams) != set(decode_order):
        raise ValueError("decode_order must contain exactly the stream names")
    if fail_policy not in {"stop", "continue"}:
        raise ValueError("fail_policy must be 'stop' or 'continue'")

    steps: list[SicStep] = []
    failed: list[str] = []
    decoded_power_w = 0.0
    residual_sic_fraction = min(max(float(residual_sic_fraction), 0.0), 1.0)

    for idx, stream_name in enumerate(decode_order):
        stream = streams[stream_name]
        future_names = decode_order[idx + 1 :]
        future_interference = sum(streams[name].received_power_w for name in future_names)
        residual_interference = residual_sic_fraction * decoded_power_w
        interference = future_interference + residual_interference
        denom = noise_power_w + interference
        sinr = stream.received_power_w / denom if denom > 0 else float("inf")
        capacity = shannon_capacity_bps(
            bandwidth_hz=bandwidth_hz,
            signal_power_w=stream.received_power_w,
            noise_power_w=noise_power_w,
            interference_power_w=interference,
        )
        success = stream.rate_bps <= capacity + tolerance_bps
        steps.append(
            SicStep(
                stream=stream_name,
                sinr=sinr,
                capacity_bps=capacity,
                requested_rate_bps=stream.rate_bps,
                success=success,
                interference_w=interference,
                residual_interference_w=residual_interference,
            )
        )
        if not success:
            failed.append(stream_name)
            if fail_policy == "stop":
                failed.extend(name for name in future_names if name not in failed)
                break
        decoded_power_w += stream.received_power_w

    return SicResult(
        success=not failed,
        order=decode_order,
        steps=steps,
        failed_streams=failed,
    )
