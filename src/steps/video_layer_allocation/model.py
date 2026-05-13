from __future__ import annotations

import itertools
import statistics
from dataclasses import dataclass

from src.app.svc_ladder import VideoLayer, cumulative_bitrate, layer_options, predicted_vmaf, selection


@dataclass(frozen=True)
class Step2SuInput:
    pair_id: str
    pu_id: str
    su_id: str
    alpha_opt: float
    su_common_mbps: float
    su_private_mbps: float
    su_total_mbps: float
    phy_feasible: bool
    role: str = "SU"


@dataclass(frozen=True)
class VideoLayerAllocationConfig:
    vmaf_min: float = 60.001
    pu_vmaf_min: float | None = None
    fairness_penalty_lambda: float = 0.0
    require_phy_feasible: bool = True
    strict_vmaf_min: bool = True
    default_weight: float = 1.0
    user_weights: dict[str, float] | None = None


@dataclass(frozen=True)
class UserLayerSelection:
    pair_id: str
    role: str
    su_id: str
    available_rate_mbps: float
    selected_layer_id: int
    selected_layer_name: str
    selected_svc_bitrate_mbps: float
    selected_vmaf: float
    vmaf_margin: float
    rate_margin_mbps: float
    layer_feasible: bool
    qoe_feasible: bool


@dataclass(frozen=True)
class LayerCandidate:
    layer_ids: tuple[int, ...]
    objective: float
    total_vmaf: float
    min_vmaf: float
    vmaf_variance: float
    rate_feasible: bool
    qoe_feasible: bool


@dataclass(frozen=True)
class VideoLayerAllocationResult:
    user_selections: tuple[UserLayerSelection, ...]
    objective_value: float
    total_vmaf: float
    min_vmaf: float
    rate_feasible: bool
    qoe_feasible: bool
    candidates: tuple[LayerCandidate, ...]


def allocate_video_layers(
    users: list[Step2SuInput],
    layers_by_user: dict[str, list[VideoLayer]],
    config: VideoLayerAllocationConfig,
) -> VideoLayerAllocationResult:
    active_users = [
        user
        for user in users
        if user.phy_feasible or not config.require_phy_feasible
    ]
    if not active_users:
        raise ValueError("No Step 2 SU input is feasible for Step 3")

    candidates = [
        _evaluate_candidate(active_users, layers_by_user, layer_ids, config)
        for layer_ids in itertools.product(
            *[_layer_options_for_user(layers_by_user, user.su_id) for user in active_users]
        )
    ]
    if not candidates:
        raise RuntimeError("No video layer candidates were evaluated")

    valid = [candidate for candidate in candidates if candidate.rate_feasible and candidate.qoe_feasible]
    fallback = [candidate for candidate in candidates if candidate.rate_feasible]
    selected = max(valid or fallback or candidates, key=lambda item: item.objective)
    selections = tuple(
        _selection_for_user(user, _layers_for_user(layers_by_user, user.su_id), layer_id, config)
        for user, layer_id in zip(active_users, selected.layer_ids, strict=True)
    )
    return VideoLayerAllocationResult(
        user_selections=selections,
        objective_value=selected.objective,
        total_vmaf=selected.total_vmaf,
        min_vmaf=selected.min_vmaf,
        rate_feasible=selected.rate_feasible,
        qoe_feasible=selected.qoe_feasible,
        candidates=tuple(candidates),
    )


def _evaluate_candidate(
    users: list[Step2SuInput],
    layers_by_user: dict[str, list[VideoLayer]],
    layer_ids: tuple[int, ...],
    config: VideoLayerAllocationConfig,
) -> LayerCandidate:
    vmafs: list[float] = []
    rate_feasible = True
    qoe_feasible = True
    weighted_vmaf = 0.0
    for user, layer_id in zip(users, layer_ids, strict=True):
        layers = _layers_for_user(layers_by_user, user.su_id)
        bitrate_mbps = cumulative_bitrate(layers, layer_id) / 1_000_000.0
        vmaf = predicted_vmaf(layers, layer_id)
        if bitrate_mbps > user.su_total_mbps + 1e-9:
            rate_feasible = False
        if _violates_vmaf(vmaf, config, user.role):
            qoe_feasible = False
        vmafs.append(vmaf)
        weighted_vmaf += _weight_for_user(config, user.su_id) * vmaf

    variance = statistics.pvariance(vmafs) if len(vmafs) > 1 else 0.0
    objective = weighted_vmaf - config.fairness_penalty_lambda * variance
    return LayerCandidate(
        layer_ids=layer_ids,
        objective=objective,
        total_vmaf=sum(vmafs),
        min_vmaf=min(vmafs),
        vmaf_variance=variance,
        rate_feasible=rate_feasible,
        qoe_feasible=qoe_feasible,
    )


def _selection_for_user(
    user: Step2SuInput,
    layers: list[VideoLayer],
    layer_id: int,
    config: VideoLayerAllocationConfig,
) -> UserLayerSelection:
    chosen = selection(layers, layer_id)
    bitrate_mbps = chosen.cumulative_bitrate_bps / 1_000_000.0
    vmaf_min = _vmaf_min_for_role(config, user.role)
    vmaf_margin = chosen.predicted_vmaf - vmaf_min
    rate_margin = user.su_total_mbps - bitrate_mbps
    return UserLayerSelection(
        pair_id=user.pair_id,
        role=user.role,
        su_id=user.su_id,
        available_rate_mbps=user.su_total_mbps,
        selected_layer_id=layer_id,
        selected_layer_name=chosen.layer_name,
        selected_svc_bitrate_mbps=bitrate_mbps,
        selected_vmaf=chosen.predicted_vmaf,
        vmaf_margin=vmaf_margin,
        rate_margin_mbps=rate_margin,
        layer_feasible=rate_margin >= -1e-9,
        qoe_feasible=not _violates_vmaf(chosen.predicted_vmaf, config, user.role),
    )


def _layer_options_for_user(layers_by_user: dict[str, list[VideoLayer]], user_id: str) -> list[int]:
    return layer_options(_layers_for_user(layers_by_user, user_id))


def _layers_for_user(layers_by_user: dict[str, list[VideoLayer]], user_id: str) -> list[VideoLayer]:
    return layers_by_user.get(user_id) or layers_by_user.get(user_id.lower()) or layers_by_user["default"]


def _weight_for_user(config: VideoLayerAllocationConfig, user_id: str) -> float:
    weights = config.user_weights or {}
    return float(weights.get(user_id, weights.get(user_id.lower(), config.default_weight)))


def _vmaf_min_for_role(config: VideoLayerAllocationConfig, role: str) -> float:
    if role.upper() == "PU" and config.pu_vmaf_min is not None:
        return config.pu_vmaf_min
    return config.vmaf_min


def _violates_vmaf(vmaf: float, config: VideoLayerAllocationConfig, role: str) -> bool:
    vmaf_min = _vmaf_min_for_role(config, role)
    if config.strict_vmaf_min:
        return vmaf <= vmaf_min
    return vmaf < vmaf_min
