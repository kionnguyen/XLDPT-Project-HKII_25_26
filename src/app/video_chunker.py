from __future__ import annotations

from pathlib import Path


def build_chunk_command(
    input_path: str | Path,
    output_pattern: str | Path,
    chunk_duration_s: float,
) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:v",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_duration_s),
        "-reset_timestamps",
        "1",
        str(output_pattern),
    ]
