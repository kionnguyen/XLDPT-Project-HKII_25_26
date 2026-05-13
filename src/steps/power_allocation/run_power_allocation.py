from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

from src.steps.power_allocation.model import (
    PairInput,
    PowerAllocationConfig,
    PowerAllocationResult,
    lagrangian_power_allocation,
    normalized_to_tx_power_w,
)
from src.steps.power_allocation.plotting import (
    plot_lagrangian_convergence,
    plot_pair_throughput,
)
from src.utils.config import ensure_dirs, load_yaml


def load_candidate_pairs(path: Path, limit: int | None = None) -> list[PairInput]:
    with path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if limit is not None and len(rows) < limit:
        raise ValueError(f"Need at least {limit} candidate pairs in {path}")

    def sum_rate(row: dict[str, str]) -> float:
        p0 = float(row["pu_power_norm"])
        pm = float(row["su_power_norm"])
        import math

        return math.log2(1.0 + p0 + pm)

    selected = sorted(rows, key=sum_rate, reverse=True)
    if limit is not None:
        selected = selected[:limit]
    return [
        PairInput(
            pair_id=f"{row['pu_id']}-{row['su_id']}",
            resource_block=int(row["resource_block"]),
            pu_id=row["pu_id"],
            su_id=row["su_id"],
            primary_rate=float(row["primary_rate"]),
            secondary_rate=float(row["secondary_rate"]),
            pu_power_norm=float(row["pu_power_norm"]),
            su_power_norm_max=float(row["su_power_norm"]),
            admission_threshold_norm=float(row["admission_threshold_norm"]),
            admission_margin_db=float(row["margin_db"]),
        )
        for row in selected
    ]


def config_from_yaml(config: dict, pair_count: int) -> PowerAllocationConfig:
    cfg = config.get("power_allocation", {})
    return PowerAllocationConfig(
        bandwidth_mhz=float(cfg.get("bandwidth_mhz", 1.0)),
        noise_density_dbm_hz=float(cfg.get("noise_density_dbm_hz", -174.0)),
        fixed_channel_abs=float(cfg.get("fixed_channel_abs", 1.0)),
        w_pu=float(cfg.get("w_pu", 2.0)),
        w_su=float(cfg.get("w_su", 1.0)),
        power_budget_fraction=float(cfg.get("power_budget_fraction", pair_count)),
        alpha_min=float(cfg.get("alpha_min", 0.05)),
        alpha_min_fair=float(cfg.get("alpha_min_fair", 0.5)),
        alpha_max=float(cfg.get("alpha_max", 1.0)),
        alpha_step=float(cfg.get("alpha_step", 0.01)),
        su_common_min_fraction=float(cfg.get("su_common_min_fraction", 0.05)),
        base_layer_rate_mbps=float(cfg.get("base_layer_rate_mbps", 1.0)),
        gamma_min=float(cfg.get("gamma_min", 0.0)),
        inter_pair_interference_factor=float(
            cfg.get("inter_pair_interference_factor", 0.0)
        ),
        iterations=int(cfg.get("iterations", 80)),
        inner_iterations=int(cfg.get("inner_iterations", 40)),
        step_size=float(cfg.get("step_size", 0.5)),
        primal_step_size=float(cfg.get("primal_step_size", 0.08)),
        step_decay_power=float(cfg.get("step_decay_power", 0.5)),
        primal_step_decay_power=float(cfg.get("primal_step_decay_power", 0.5)),
        min_step_size=float(cfg.get("min_step_size", 1e-4)),
        min_primal_step_size=float(cfg.get("min_primal_step_size", 1e-4)),
        dynamic_penalty_initial=float(cfg.get("dynamic_penalty_initial", 1.0)),
        dynamic_penalty_growth=float(cfg.get("dynamic_penalty_growth", 1.08)),
        dynamic_penalty_decay=float(cfg.get("dynamic_penalty_decay", 0.995)),
        dynamic_penalty_max=float(cfg.get("dynamic_penalty_max", 50.0)),
        convergence_tol=float(cfg.get("convergence_tol", 1e-5)),
    )


def run(config: dict, input_csv: Path, output_dir: Path) -> PowerAllocationResult:
    pair_count = int(config.get("power_allocation", {}).get("pair_count", 2))
    selected_pairs = load_candidate_pairs(input_csv, limit=pair_count)
    allocation_config = config_from_yaml(config, len(selected_pairs))
    result = lagrangian_power_allocation(selected_pairs, allocation_config)

    csv_dir = output_dir / "csv"
    plot_dir = output_dir / "plots"
    ensure_dirs(csv_dir, plot_dir)
    write_pair_solutions(
        csv_dir / "step2_power_allocation_pairs.csv", result, allocation_config
    )
    write_user_throughput(csv_dir / "step2_power_allocation_users.csv", result)
    iteration_csv = csv_dir / "step2_lagrangian_iterations.csv"
    write_iterations(iteration_csv, result)
    plot_lagrangian_convergence(
        iteration_csv, plot_dir / "step2_lagrangian_convergence.png"
    )
    plot_pair_throughput(
        csv_dir / "step2_power_allocation_pairs.csv",
        plot_dir / "step2_pair_throughput.png",
    )
    return result


def write_pair_solutions(
    path: Path, result: PowerAllocationResult, config: PowerAllocationConfig
) -> None:
    rows = []
    for solution in result.pair_solutions:
        pair = solution.pair
        rates = solution.rates
        margins = solution.margins
        rows.append(
            {
                "pair_id": pair.pair_id,
                "resource_block": pair.resource_block,
                "pu_id": pair.pu_id,
                "su_id": pair.su_id,
                "alpha_opt": solution.alpha,
                "P0_norm": pair.pu_power_norm,
                "Pm_norm_max": pair.su_power_norm_max,
                "Pm_norm_allocated": solution.su_power_norm,
                "fixed_channel_abs": config.fixed_channel_abs,
                "P0_tx_w": normalized_to_tx_power_w(pair.pu_power_norm, config),
                "Pm_tx_max_w": normalized_to_tx_power_w(pair.su_power_norm_max, config),
                "Pm_tx_allocated_w": normalized_to_tx_power_w(
                    solution.su_power_norm, config
                ),
                "theta_norm": rates.theta_norm,
                "inter_pair_interference_norm": rates.inter_pair_interference_norm,
                "effective_noise_norm": rates.effective_noise_norm,
                "gamma_su_common": rates.gamma_su_common,
                "gamma_pu_private": rates.gamma_pu_private,
                "gamma_su_private": rates.gamma_su_private,
                "R1_su_common_mbps": rates.su_common_mbps,
                "R2_pu_private_mbps": rates.pu_private_mbps,
                "R3_su_private_mbps": rates.su_private_mbps,
                "PU_total_mbps": rates.pu_total_mbps,
                "SU_total_mbps": rates.su_total_mbps,
                "pair_total_mbps": rates.pair_total_mbps,
                "sum_capacity_mbps": rates.sum_capacity_mbps,
                "power_margin": margins.power_margin,
                "pu_rate_margin_mbps": margins.pu_rate_margin_mbps,
                "su_rate_margin_mbps": margins.su_rate_margin_mbps,
                "alpha_fair_margin": margins.alpha_fair_margin,
                "delay_margin_mbps": margins.delay_margin_mbps,
                "reliability_margin": margins.reliability_margin,
                "theta_lower_margin": margins.theta_lower_margin,
                "theta_upper_margin": margins.theta_upper_margin,
                "su_common_power_margin": margins.su_common_power_margin,
                "phy_feasible": margins.feasible,
            }
        )
    _write_csv(path, rows)


def write_user_throughput(path: Path, result: PowerAllocationResult) -> None:
    rows = []
    for solution in result.pair_solutions:
        pair = solution.pair
        rates = solution.rates
        rows.append(
            {
                "pair_id": pair.pair_id,
                "resource_block": pair.resource_block,
                "user_id": pair.pu_id,
                "role": "PU",
                "allocated_power_fraction": 1.0,
                "common_throughput_mbps": 0.0,
                "private_throughput_mbps": rates.pu_private_mbps,
                "total_throughput_mbps": rates.pu_total_mbps,
            }
        )
        rows.append(
            {
                "pair_id": pair.pair_id,
                "resource_block": pair.resource_block,
                "user_id": pair.su_id,
                "role": "SU",
                "allocated_power_fraction": solution.alpha,
                "common_throughput_mbps": rates.su_common_mbps,
                "private_throughput_mbps": rates.su_private_mbps,
                "total_throughput_mbps": rates.su_total_mbps,
            }
        )
    _write_csv(path, rows)


def write_iterations(path: Path, result: PowerAllocationResult) -> None:
    rows = [
        {
            "iteration": item.iteration,
            "objective": item.objective,
            "lagrangian_value": item.lagrangian_value,
            "alpha_values": ";".join(f"{value:.6g}" for value in item.alpha_values),
            "power_margin": item.power_margin,
            "feasible": item.feasible,
            "lambda_power": item.lambda_power,
        }
        for item in result.iterations
    ]
    _write_csv(path, rows)


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dirs(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        if not rows:
            return
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(result: PowerAllocationResult) -> list[str]:
    lines = [
        "Step 2 power allocation summary:",
        f"  objective={result.objective_value:.6f}",
        f"  feasible={result.feasible}",
    ]
    for solution in result.pair_solutions:
        rates = solution.rates
        lines.append(
            f"  {solution.pair.pair_id}: alpha={solution.alpha:.3f}, "
            f"PU={rates.pu_total_mbps:.3f} Mbps, SU={rates.su_total_mbps:.3f} Mbps, "
            f"total={rates.pair_total_mbps:.3f} Mbps"
        )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 2 CR-RSMA power allocation.")
    parser.add_argument("--config", default="configs/power_allocation_step2.yaml")
    parser.add_argument(
        "--input-csv",
        default="results/admission_cr_rsma_multiuser/csv/step2_candidate_pairs.csv",
    )
    parser.add_argument("--output-dir", default="results/power_allocation_step2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    result = run(config, Path(args.input_csv), Path(args.output_dir))
    for line in summarize(result):
        print(line)


if __name__ == "__main__":
    main()
