from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoLayer:
    layer_id: int
    name: str
    height: int
    target_bitrate_bps: float
    estimated_vmaf: float
    priority_score: float = 1.0
    encoded_file_path: str | None = None


@dataclass(frozen=True)
class LayerSelection:
    highest_layer: int
    cumulative_bitrate_bps: float
    predicted_vmaf: float
    layer_name: str
    layer_priority_score: float
    cumulative_priority_score: float
    normalized_priority_score: float


def build_layers(video_config: dict) -> list[VideoLayer]:
    max_height = int(video_config.get("source_max_height", 10**9))
    layers: list[VideoLayer] = []
    for idx, item in enumerate(video_config.get("layers", [])):
        height = int(item["height"])
        if height > max_height:
            continue
        layers.append(
            VideoLayer(
                layer_id=len(layers),
                name=str(item.get("name", f"layer_{idx}")),
                height=height,
                target_bitrate_bps=float(item["target_bitrate_kbps"]) * 1000.0,
                estimated_vmaf=float(item.get("estimated_vmaf", default_vmaf_for_height(height))),
                priority_score=float(
                    item.get(
                        "priority_score",
                        default_priority_score(len(layers), height),
                    )
                ),
                encoded_file_path=item.get("encoded_file_path"),
            )
        )
    if not layers:
        raise ValueError("At least one video layer is required")
    return layers


def build_user_layers(video_config: dict) -> dict[str, list[VideoLayer]]:
    """Build SU-specific ladders when measured user layers are present."""
    user_layers = video_config.get("user_layers")
    if isinstance(user_layers, dict) and user_layers:
        built: dict[str, list[VideoLayer]] = {}
        for user in ("su1", "su2"):
            items = user_layers.get(user)
            if not items:
                built[user] = build_layers(video_config)
                continue
            built[user] = build_layers({**video_config, "layers": items})
        return built

    shared = build_layers(video_config)
    return {"su1": shared, "su2": shared}


def default_vmaf_for_height(height: int) -> float:
    if height <= 360:
        return 55.0
    if height <= 480:
        return 68.0
    if height <= 720:
        return 78.0
    return 92.0


def default_priority_score(layer_id: int, height: int) -> float:
    """Return decreasing SVC importance weights: base > lower enh > higher enh."""
    if layer_id <= 0 or height <= 360:
        return 1.0
    if height <= 480:
        return 0.75
    if height <= 720:
        return 0.5
    return 0.25


def layer_options(layers: list[VideoLayer]) -> list[int]:
    """Return selectable highest-layer indices. -1 means no SU video delivered."""
    return [-1] + [layer.layer_id for layer in layers]


def cumulative_bitrate(layers: list[VideoLayer], highest_layer: int) -> float:
    if highest_layer < 0:
        return 0.0
    return sum(layer.target_bitrate_bps for layer in layers[: highest_layer + 1])


def cumulative_priority_score(layers: list[VideoLayer], highest_layer: int) -> float:
    if highest_layer < 0:
        return 0.0
    return sum(layer.priority_score for layer in layers[: highest_layer + 1])


def layer_priority_score(layers: list[VideoLayer], highest_layer: int) -> float:
    if highest_layer < 0:
        return 0.0
    return layers[highest_layer].priority_score


def layer_priority_scores(layers: list[VideoLayer]) -> dict[str, float]:
    return {layer.name: layer.priority_score for layer in layers}


def total_priority_score(layers: list[VideoLayer]) -> float:
    return sum(layer.priority_score for layer in layers)


def normalized_priority_score(layers: list[VideoLayer], highest_layer: int) -> float:
    total = total_priority_score(layers)
    if total <= 0:
        return 0.0
    return cumulative_priority_score(layers, highest_layer) / total


def predicted_vmaf(layers: list[VideoLayer], highest_layer: int) -> float:
    if highest_layer < 0:
        return 0.0
    return layers[highest_layer].estimated_vmaf


def selection(layers: list[VideoLayer], highest_layer: int) -> LayerSelection:
    if highest_layer < 0:
        return LayerSelection(-1, 0.0, 0.0, "none", 0.0, 0.0, 0.0)
    return LayerSelection(
        highest_layer=highest_layer,
        cumulative_bitrate_bps=cumulative_bitrate(layers, highest_layer),
        predicted_vmaf=predicted_vmaf(layers, highest_layer),
        layer_name=layers[highest_layer].name,
        layer_priority_score=layer_priority_score(layers, highest_layer),
        cumulative_priority_score=cumulative_priority_score(layers, highest_layer),
        normalized_priority_score=normalized_priority_score(layers, highest_layer),
    )


def highest_contiguous_success(success_flags: list[bool]) -> int:
    highest = -1
    for idx, success in enumerate(success_flags):
        if not success:
            break
        highest = idx
    return highest


def ffmpeg_ladder_commands(
    input_path: str | Path,
    output_dir: str | Path,
    layers: list[VideoLayer],
    fps: int | None = None,
) -> list[list[str]]:
    commands: list[list[str]] = []
    input_path = str(input_path)
    output_dir = Path(output_dir)
    for layer in layers:
        out_path = output_dir / f"{Path(input_path).stem}_{layer.name}_{layer.height}p.mp4"
        vf = f"scale=-2:{layer.height},format=yuv420p"
        if fps:
            vf = f"{vf},fps={fps}"
        commands.append(
            [
                "ffmpeg",
                "-y",
                "-i",
                input_path,
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-b:v",
                str(int(layer.target_bitrate_bps)),
                "-an",
                str(out_path),
            ]
        )
    return commands
