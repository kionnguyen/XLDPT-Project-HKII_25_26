from __future__ import annotations

import math
from dataclasses import dataclass

from src.phy.sic import SicResult


@dataclass(frozen=True)
class TransmissionConfig:
    enabled: bool = True
    mode: str = "probabilistic"
    p_min: float = 0.0
    p_max: float = 1.0
    k_loss: float = 8.0
    residual_sic_fraction: float = 0.0


@dataclass(frozen=True)
class StreamImpairment:
    stream: str
    user: str
    sinr: float
    capacity_bps: float
    requested_rate_bps: float
    margin_bps: float
    loss_probability: float
    delivered_rate_bps: float


def load_transmission_config(config: dict) -> TransmissionConfig:
    item = config.get("transmission", {})
    return TransmissionConfig(
        enabled=bool(item.get("enabled", True)),
        mode=str(item.get("loss_model", item.get("mode", "probabilistic"))),
        p_min=float(item.get("p_min", 0.0)),
        p_max=float(item.get("p_max", 1.0)),
        k_loss=float(item.get("k_loss", 8.0)),
        residual_sic_fraction=float(item.get("residual_sic_fraction", 0.0)),
    )


def stream_user(stream_name: str) -> str:
    if stream_name == "pu":
        return "pu"
    if stream_name.startswith("su1"):
        return "su1"
    if stream_name.startswith("su2"):
        return "su2"
    return stream_name


def loss_probability(margin_bps: float, rate_bps: float, cfg: TransmissionConfig) -> float:
    if not cfg.enabled or rate_bps <= 0:
        return 0.0
    if cfg.mode == "hard":
        return 0.0 if margin_bps >= 0 else 1.0
    if cfg.mode != "probabilistic":
        raise ValueError("transmission loss_model must be 'probabilistic' or 'hard'")

    p_min = min(max(cfg.p_min, 0.0), 1.0)
    p_max = min(max(cfg.p_max, p_min), 1.0)
    exponent = min(max(cfg.k_loss * margin_bps / rate_bps, -60.0), 60.0)
    return p_min + (p_max - p_min) / (1.0 + math.exp(exponent))


def impair_sic_result(sic: SicResult, cfg: TransmissionConfig) -> list[StreamImpairment]:
    reports: list[StreamImpairment] = []
    for step in sic.steps:
        p_loss = loss_probability(step.margin_bps, step.requested_rate_bps, cfg)
        reports.append(
            StreamImpairment(
                stream=step.stream,
                user=stream_user(step.stream),
                sinr=step.sinr,
                capacity_bps=step.capacity_bps,
                requested_rate_bps=step.requested_rate_bps,
                margin_bps=step.margin_bps,
                loss_probability=p_loss,
                delivered_rate_bps=step.requested_rate_bps * (1.0 - p_loss),
            )
        )
    return reports


def impair_user_rates(
    user_rates_bps: dict[str, float],
    capacities_bps: dict[str, float],
    sinr_by_user: dict[str, float],
    cfg: TransmissionConfig,
) -> list[StreamImpairment]:
    reports: list[StreamImpairment] = []
    for user, requested in user_rates_bps.items():
        if requested <= 0:
            continue
        capacity = capacities_bps.get(user, 0.0)
        margin = capacity - requested
        p_loss = loss_probability(margin, requested, cfg)
        reports.append(
            StreamImpairment(
                stream=user,
                user=user,
                sinr=sinr_by_user.get(user, 0.0),
                capacity_bps=capacity,
                requested_rate_bps=requested,
                margin_bps=margin,
                loss_probability=p_loss,
                delivered_rate_bps=requested * (1.0 - p_loss),
            )
        )
    return reports


def aggregate_user_delivery(
    reports: list[StreamImpairment],
    users: tuple[str, ...] = ("pu", "su1", "su2"),
) -> tuple[dict[str, float], dict[str, float]]:
    delivered = {user: 0.0 for user in users}
    requested = {user: 0.0 for user in users}
    weighted_loss = {user: 0.0 for user in users}

    for report in reports:
        if report.user not in delivered:
            continue
        delivered[report.user] += report.delivered_rate_bps
        requested[report.user] += report.requested_rate_bps
        weighted_loss[report.user] += report.loss_probability * report.requested_rate_bps

    for user in users:
        weighted_loss[user] = weighted_loss[user] / requested[user] if requested[user] > 0 else 0.0
    return delivered, weighted_loss


def min_margin_bps(reports: list[StreamImpairment]) -> float:
    if not reports:
        return 0.0
    return min(report.margin_bps for report in reports)


def min_sinr(reports: list[StreamImpairment]) -> float:
    if not reports:
        return 0.0
    return min(report.sinr for report in reports)
