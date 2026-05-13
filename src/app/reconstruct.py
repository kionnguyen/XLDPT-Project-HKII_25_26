from __future__ import annotations

from src.app.svc_ladder import cumulative_bitrate, highest_contiguous_success, predicted_vmaf, selection, VideoLayer


def delivered_highest_layer(requested_highest_layer: int, stream_success: bool) -> int:
    if requested_highest_layer < 0 or not stream_success:
        return -1
    flags = [True] * (requested_highest_layer + 1)
    return highest_contiguous_success(flags)


def delivered_highest_layer_from_flags(success_flags: list[bool]) -> int:
    return highest_contiguous_success(success_flags)


def delivered_highest_layer_from_bitrate(
    layers: list[VideoLayer],
    requested_highest_layer: int,
    delivered_bitrate_bps: float,
) -> int:
    if requested_highest_layer < 0 or delivered_bitrate_bps <= 0:
        return -1
    highest = -1
    for layer_id in range(0, requested_highest_layer + 1):
        if cumulative_bitrate(layers, layer_id) <= delivered_bitrate_bps:
            highest = layer_id
        else:
            break
    return highest


def degraded_vmaf_from_layer_delivery(
    layers: list[VideoLayer],
    delivered_highest_layer: int,
    weighted_loss_probability: float,
    loss_vmaf_penalty: float,
) -> float:
    if delivered_highest_layer < 0:
        return 0.0
    base_vmaf = predicted_vmaf(layers, delivered_highest_layer)
    penalty = max(weighted_loss_probability, 0.0) * max(loss_vmaf_penalty, 0.0)
    return min(max(base_vmaf - penalty, 0.0), 100.0)


def delivered_layer_name(layers: list[VideoLayer], delivered_highest_layer: int) -> str:
    return selection(layers, delivered_highest_layer).layer_name
