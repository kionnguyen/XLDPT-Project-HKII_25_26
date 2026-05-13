from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

from src.app.svc_ladder import VideoLayer, build_layers, selection
from src.steps.video_layer_allocation.model import (
    Step2SuInput,
    UserLayerSelection,
    VideoLayerAllocationConfig,
    VideoLayerAllocationResult,
    allocate_video_layers,
)
from src.steps.video_layer_allocation.plotting import plot_step3_results
from src.utils.config import ensure_dirs, load_yaml


def load_step2_su_inputs(path: Path, include_pu: bool = False) -> list[Step2SuInput]:
    with path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No Step 2 rows found in {path}")
    users: list[Step2SuInput] = []
    for row in rows:
        phy_feasible = _as_bool(row["phy_feasible"])
        if include_pu:
            users.append(
                Step2SuInput(
                    pair_id=row["pair_id"],
                    pu_id=row["pu_id"],
                    su_id=row["pu_id"],
                    alpha_opt=1.0,
                    su_common_mbps=0.0,
                    su_private_mbps=float(row["R2_pu_private_mbps"]),
                    su_total_mbps=float(row["PU_total_mbps"]),
                    phy_feasible=phy_feasible,
                    role="PU",
                )
            )
        users.append(
            Step2SuInput(
                pair_id=row["pair_id"],
                pu_id=row["pu_id"],
                su_id=row["su_id"],
                alpha_opt=float(row["alpha_opt"]),
                su_common_mbps=float(row["R1_su_common_mbps"]),
                su_private_mbps=float(row["R3_su_private_mbps"]),
                su_total_mbps=float(row["SU_total_mbps"]),
                phy_feasible=phy_feasible,
                role="SU",
            )
        )
    return users


def layer_config_from_yaml(config: dict) -> dict[str, list[VideoLayer]]:
    video_config = config.get("video", {})
    user_layers = video_config.get("user_layers")
    if isinstance(user_layers, dict) and user_layers:
        layers_by_user = {
            user_id: build_layers({**video_config, "layers": layers})
            for user_id, layers in user_layers.items()
        }
        layers_by_user["default"] = build_layers(video_config)
        return layers_by_user
    return {"default": build_layers(video_config)}


def allocation_config_from_yaml(config: dict) -> VideoLayerAllocationConfig:
    cfg = config.get("video_layer_allocation", {})
    return VideoLayerAllocationConfig(
        vmaf_min=float(cfg.get("vmaf_min", 60.0)),
        pu_vmaf_min=float(cfg["pu_vmaf_min"]) if "pu_vmaf_min" in cfg else None,
        fairness_penalty_lambda=float(cfg.get("fairness_penalty_lambda", 0.0)),
        require_phy_feasible=bool(cfg.get("require_phy_feasible", True)),
        strict_vmaf_min=bool(cfg.get("strict_vmaf_min", True)),
        default_weight=float(cfg.get("default_weight", 1.0)),
        user_weights={str(key): float(value) for key, value in dict(cfg.get("user_weights", {})).items()},
    )


def run(config: dict, step2_csv: Path, output_dir: Path) -> VideoLayerAllocationResult:
    include_pu = bool(config.get("video_layer_allocation", {}).get("include_pu", False))
    users = load_step2_su_inputs(step2_csv, include_pu=include_pu)
    layers_by_user = layer_config_from_yaml(config)
    allocation_config = allocation_config_from_yaml(config)
    result = allocate_video_layers(users, layers_by_user, allocation_config)
    candidate_users = [
        user for user in users if user.phy_feasible or not allocation_config.require_phy_feasible
    ]

    csv_dir = output_dir / "csv"
    ensure_dirs(csv_dir)
    selection_csv = csv_dir / "step3_video_layer_selection.csv"
    candidate_csv = csv_dir / "step3_video_layer_candidates.csv"
    write_user_selections(selection_csv, result.user_selections)
    write_candidates(candidate_csv, result, candidate_users, layers_by_user)
    write_summary(csv_dir / "step3_video_layer_summary.csv", result)
    plot_step3_results(candidate_csv, selection_csv, output_dir / "plots")
    return result


def write_user_selections(path: Path, selections: Iterable[UserLayerSelection]) -> None:
    rows = [
        {
            "pair_id": item.pair_id,
            "role": item.role,
            "user_id": item.su_id,
            "R_available_mbps": item.available_rate_mbps,
            "selected_layer_id": item.selected_layer_id,
            "selected_layer_name": item.selected_layer_name,
            "selected_svc_bitrate_mbps": item.selected_svc_bitrate_mbps,
            "selected_vmaf": item.selected_vmaf,
            "vmaf_margin": item.vmaf_margin,
            "rate_margin_mbps": item.rate_margin_mbps,
            "layer_feasible": item.layer_feasible,
            "qoe_feasible": item.qoe_feasible,
        }
        for item in selections
    ]
    _write_csv(path, rows)


def write_candidates(
    path: Path,
    result: VideoLayerAllocationResult,
    users: list[Step2SuInput],
    layers_by_user: dict[str, list[VideoLayer]],
) -> None:
    rows = []
    for candidate in result.candidates:
        row: dict[str, object] = {
            "objective": candidate.objective,
            "total_vmaf": candidate.total_vmaf,
            "min_vmaf": candidate.min_vmaf,
            "vmaf_variance": candidate.vmaf_variance,
            "rate_feasible": candidate.rate_feasible,
            "qoe_feasible": candidate.qoe_feasible,
        }
        for user, layer_id in zip(users, candidate.layer_ids, strict=True):
            chosen = selection(_layers_for_user(layers_by_user, user.su_id), layer_id)
            prefix = user.su_id
            row[f"{prefix}_layer_id"] = layer_id
            row[f"{prefix}_layer_name"] = chosen.layer_name
            row[f"{prefix}_bitrate_mbps"] = chosen.cumulative_bitrate_bps / 1_000_000.0
            row[f"{prefix}_vmaf"] = chosen.predicted_vmaf
        rows.append(row)
    _write_csv(path, rows)


def write_summary(path: Path, result: VideoLayerAllocationResult) -> None:
    rows = [
        {
            "objective": result.objective_value,
            "total_vmaf": result.total_vmaf,
            "min_vmaf": result.min_vmaf,
            "rate_feasible": result.rate_feasible,
            "qoe_feasible": result.qoe_feasible,
        }
    ]
    _write_csv(path, rows)


def summarize(result: VideoLayerAllocationResult) -> list[str]:
    lines = [
        "Step 3 video layer allocation summary:",
        f"  objective={result.objective_value:.3f}",
        f"  total_vmaf={result.total_vmaf:.3f}",
        f"  min_vmaf={result.min_vmaf:.3f}",
        f"  qoe_feasible={result.qoe_feasible}",
    ]
    for item in result.user_selections:
        lines.append(
            f"  {item.su_id}: layer={item.selected_layer_name}, "
            f"bitrate={item.selected_svc_bitrate_mbps:.3f} Mbps, "
            f"VMAF={item.selected_vmaf:.3f}, rate_margin={item.rate_margin_mbps:.6f} Mbps"
        )
    return lines


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dirs(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        if not rows:
            return
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _layers_for_user(layers_by_user: dict[str, list[VideoLayer]], user_id: str) -> list[VideoLayer]:
    return layers_by_user.get(user_id) or layers_by_user.get(user_id.lower()) or layers_by_user["default"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 3 SVC video layer allocation.")
    parser.add_argument("--config", default="configs/video_layer_allocation_step3.yaml")
    parser.add_argument(
        "--step2-csv",
        default="results/power_allocation_step2_common_stream_physical/csv/step2_power_allocation_pairs.csv",
    )
    parser.add_argument("--output-dir", default="results/video_layer_allocation_step3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    result = run(config, Path(args.step2_csv), Path(args.output_dir))
    for line in summarize(result):
        print(line)


if __name__ == "__main__":
    main()
