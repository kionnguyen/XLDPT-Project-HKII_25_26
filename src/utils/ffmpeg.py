from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def has_executable(name: str) -> bool:
    return shutil.which(name) is not None


def ffmpeg_has_libvmaf() -> bool:
    if not has_executable("ffmpeg"):
        return False
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        check=False,
        capture_output=True,
        text=True,
    )
    return "libvmaf" in proc.stdout


def probe_bitrate_bps(path: str | Path) -> float:
    if not has_executable("ffprobe"):
        raise RuntimeError("ffprobe is not available")
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=bit_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    return float(data["format"]["bit_rate"])
