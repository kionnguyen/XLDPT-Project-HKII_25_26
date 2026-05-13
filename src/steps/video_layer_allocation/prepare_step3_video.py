from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.app.svc_ladder import VideoLayer, build_layers
from src.app.vmaf_eval import parse_vmaf_json
from src.utils.config import ensure_dirs, load_yaml


def find_tool(name: str, env_name: str) -> str:
    from_env = os.environ.get(env_name)
    if from_env and Path(from_env).exists():
        return from_env
    from_path = shutil.which(name)
    if from_path:
        return from_path
    winget_link = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    if winget_link.exists():
        return str(winget_link)
    raise RuntimeError(f"Cannot find {name}. Add it to PATH or set {env_name}.")


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def probe_stream(ffprobe: str, video_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    return streams[0]


def probe_bitrate(ffprobe: str, video_path: Path) -> float:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=bit_rate",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    bit_rate = json.loads(proc.stdout).get("format", {}).get("bit_rate")
    if bit_rate is None:
        return video_path.stat().st_size * 8.0
    return float(bit_rate)


def encode_layer(
    ffmpeg: str,
    source_path: Path,
    output_path: Path,
    layer: VideoLayer,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bitrate = str(int(layer.target_bitrate_bps))
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(source_path),
            "-vf",
            f"scale=-2:{layer.height}:flags=bicubic,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            str(int(layer.target_bitrate_bps * 2)),
            "-an",
            str(output_path),
        ]
    )


def compute_vmaf(
    ffmpeg: str,
    distorted_path: Path,
    reference_path: Path,
    log_path: Path,
    width: int,
    height: int,
) -> dict[str, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        f"[0:v]scale={width}:{height}:flags=bicubic,format=yuv420p,setpts=PTS-STARTPTS[dist];"
        f"[1:v]scale={width}:{height}:flags=bicubic,format=yuv420p,setpts=PTS-STARTPTS[ref];"
        f"[dist][ref]libvmaf=log_fmt=json:log_path={log_path.as_posix()}"
    )
    run_cmd(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(distorted_path),
            "-i",
            str(reference_path),
            "-lavfi",
            filter_graph,
            "-f",
            "null",
            "-",
        ]
    )
    return parse_vmaf_json(log_path)


def prepare(config: dict) -> Path:
    ffmpeg = find_tool("ffmpeg", "FFMPEG_BIN")
    ffprobe = find_tool("ffprobe", "FFPROBE_BIN")
    encode_cfg = config["video_encode"]
    encoded_dir = Path(encode_cfg["encoded_dir"])
    vmaf_dir = Path(encode_cfg["vmaf_dir"])
    csv_path = Path(encode_cfg["csv_path"])
    measured_config_path = Path(encode_cfg["measured_config_path"])
    ensure_dirs(encoded_dir, vmaf_dir, csv_path.parent, measured_config_path.parent)

    base_layers = {layer.name: layer for layer in build_layers(config["video"])}
    rows: list[dict[str, Any]] = []
    measured_user_layers: dict[str, list[dict[str, Any]]] = {}

    for user in encode_cfg["users"]:
        user_id = str(user["user_id"])
        source_path = Path(user["video"])
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        stream = probe_stream(ffprobe, source_path)
        source_width = int(stream["width"])
        source_height = int(stream["height"])
        previous_bitrate = 0.0
        measured_user_layers[user_id] = []

        for layer_name in user["layers"]:
            layer = base_layers[str(layer_name)]
            if layer.height > source_height:
                continue
            encoded_path = encoded_dir / f"{user_id}_{layer.name}_{layer.height}p.mp4"
            vmaf_log_path = vmaf_dir / f"{user_id}_{layer.name}_{layer.height}p_vmaf.json"
            encode_layer(ffmpeg, source_path, encoded_path, layer)
            measured_bitrate = probe_bitrate(ffprobe, encoded_path)
            incremental_bitrate = max(measured_bitrate - previous_bitrate, 0.0)
            previous_bitrate = measured_bitrate
            vmaf = compute_vmaf(
                ffmpeg=ffmpeg,
                distorted_path=encoded_path,
                reference_path=source_path,
                log_path=vmaf_log_path,
                width=source_width,
                height=source_height,
            )
            measured_layer = {
                "name": layer.name,
                "height": layer.height,
                "target_bitrate_kbps": round(incremental_bitrate / 1000.0, 3),
                "estimated_vmaf": round(vmaf["mean_vmaf"], 3),
                "priority_score": layer.priority_score,
                "encoded_file_path": encoded_path.as_posix(),
            }
            measured_user_layers[user_id].append(measured_layer)
            rows.append(
                {
                    "user_id": user_id,
                    "role": user["role"],
                    "source_file": source_path.as_posix(),
                    "source_width": source_width,
                    "source_height": source_height,
                    "layer_id": layer.layer_id,
                    "layer_name": layer.name,
                    "layer_height": layer.height,
                    "target_bitrate_bps": layer.target_bitrate_bps,
                    "measured_representation_bitrate_bps": measured_bitrate,
                    "layer_increment_bitrate_bps": incremental_bitrate,
                    "mean_vmaf": vmaf["mean_vmaf"],
                    "p5_vmaf": vmaf["p5_vmaf"],
                    "encoded_file_path": encoded_path.as_posix(),
                    "vmaf_log_path": vmaf_log_path.as_posix(),
                }
            )

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    measured_config = deepcopy(config)
    measured_config["video"]["user_layers"] = measured_user_layers
    measured_config["video"]["metrics_source"] = "ffmpeg_libvmaf_measured_step3"
    measured_config_path.write_text(_dump_yaml(measured_config), encoding="utf-8")
    return csv_path


def _dump_yaml(data: dict) -> str:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to write measured config.") from exc
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode Step 3 PU/SU video ladders and measure VMAF.")
    parser.add_argument("--config", default="configs/real_video_step3_users.yaml")
    args = parser.parse_args()
    csv_path = prepare(load_yaml(args.config))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
