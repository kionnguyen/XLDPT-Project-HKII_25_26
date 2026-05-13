from __future__ import annotations

import json
import subprocess
from pathlib import Path


def build_vmaf_command(
    distorted_path: str | Path,
    reference_path: str | Path,
    log_path: str | Path,
    width: int,
    height: int,
) -> list[str]:
    scale = (
        f"[0:v]scale={width}:{height}:flags=bicubic[dist];"
        f"[1:v]scale={width}:{height}:flags=bicubic[ref];"
        f"[dist][ref]libvmaf=log_fmt=json:log_path={log_path}"
    )
    return [
        "ffmpeg",
        "-i",
        str(distorted_path),
        "-i",
        str(reference_path),
        "-lavfi",
        scale,
        "-f",
        "null",
        "-",
    ]


def compute_vmaf(
    distorted_path: str | Path,
    reference_path: str | Path,
    log_path: str | Path,
    width: int,
    height: int,
) -> float:
    cmd = build_vmaf_command(distorted_path, reference_path, log_path, width, height)
    subprocess.run(cmd, check=True)
    return parse_vmaf_json(log_path)["mean_vmaf"]


def parse_vmaf_json(log_path: str | Path) -> dict[str, float]:
    data = json.loads(Path(log_path).read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    values = [
        float(frame.get("metrics", {}).get("vmaf"))
        for frame in frames
        if frame.get("metrics", {}).get("vmaf") is not None
    ]
    if not values:
        pooled = data.get("pooled_metrics", {}).get("vmaf", {})
        mean = pooled.get("mean")
        if mean is None:
            raise ValueError(f"No VMAF values found in {log_path}")
        values = [float(mean)]
    values_sorted = sorted(values)
    p5_idx = max(0, min(len(values_sorted) - 1, int(0.05 * (len(values_sorted) - 1))))
    return {
        "mean_vmaf": sum(values) / len(values),
        "p5_vmaf": values_sorted[p5_idx],
    }
