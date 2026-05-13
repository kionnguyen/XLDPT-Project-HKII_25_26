from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

from src.steps.admission.model import (
    ScenarioResult,
    run_pairing_sweep,
    run_rate_feasibility_demo,
)
from src.steps.admission.plotting import (
    pairing_matrix_rows,
    pairing_summary_rows,
    pair_rows,
    plot_pairing_count,
    plot_pairing_matrix,
    plot_rate_feasibility,
    rate_rows,
    selected_pairing_scenario,
    user_power_rows,
)
from src.utils.config import ensure_dirs, load_yaml


def _clean_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return

    def on_error(func, path, _exc_info):
        for _ in range(3):
            try:
                os.chmod(path, 0o700)
                func(path)
                return
            except OSError:
                time.sleep(0.2)

    try:
        shutil.rmtree(output_dir, onerror=on_error)
    except OSError:
        pass


def _float_range(start: float, stop: float, step: float) -> list[float]:
    values: list[float] = []
    current = start
    while current <= stop + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dirs(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _selected_step2_rows(results: list[ScenarioResult], *, primary_rate: float, secondary_rate: float) -> list[dict[str, object]]:
    rows = []
    for result in results:
        if result.trial != 0:
            continue
        if result.primary_rate != primary_rate or result.secondary_rate != secondary_rate:
            continue
        for index, pair in enumerate(result.pairs, start=1):
            rows.append(
                {
                    "resource_block": index,
                    "pu_id": pair.pu_id,
                    "su_id": pair.su_id,
                    "primary_rate": pair.primary_rate,
                    "secondary_rate": pair.secondary_rate,
                    "pu_power_norm": pair.pu_power_norm,
                    "su_power_norm": pair.su_power_norm,
                    "admission_threshold_norm": pair.admission_threshold_norm,
                    "margin_db": pair.margin_db,
                }
            )
    return rows


def run(config: dict, output_dir: Path, *, clean: bool = True) -> tuple[Path, Path, list[ScenarioResult]]:
    if clean:
        _clean_output_dir(output_dir)

    cfg = config["admission_multiuser"]
    n_pu = int(cfg.get("n_pu", 10))
    n_su_values = [int(value) for value in cfg.get("n_su_values", [20])]
    primary_rates = [float(value) for value in cfg.get("primary_rates", [0.5, 1.0])]
    secondary_rates = _float_range(
        float(cfg.get("secondary_rate_start", 0.0)),
        float(cfg.get("secondary_rate_stop", 5.0)),
        float(cfg.get("secondary_rate_step", 0.5)),
    )
    trials = int(cfg.get("trials", 200))
    seed = int(cfg.get("random_seed", 42))

    results = run_pairing_sweep(
        n_pu=n_pu,
        n_su_values=n_su_values,
        primary_rates=primary_rates,
        secondary_rates=secondary_rates,
        trials=trials,
        seed=seed,
    )

    rate_cfg = config.get("rate_feasibility", {})
    snr_values = _float_range(
        float(rate_cfg.get("snr_db_start", 7.0)),
        float(rate_cfg.get("snr_db_stop", 20.0)),
        float(rate_cfg.get("snr_db_step", 1.0)),
    )
    rate_points = run_rate_feasibility_demo(snr_db_values=snr_values)

    csv_dir = output_dir / "csv"
    plot_dir = output_dir / "plots"
    summary = pairing_summary_rows(results)
    pairs = pair_rows(results)
    powers = user_power_rows(results)
    rate_data = rate_rows(rate_points)
    selected_step2 = _selected_step2_rows(
        results,
        primary_rate=float(cfg.get("step2_primary_rate", primary_rates[-1])),
        secondary_rate=float(cfg.get("step2_secondary_rate", 1.0)),
    )
    matrix_scenario = selected_pairing_scenario(
        results,
        primary_rate=float(cfg.get("step2_primary_rate", primary_rates[-1])),
        secondary_rate=float(cfg.get("step2_secondary_rate", 1.0)),
        trial=int(cfg.get("step2_trial", 0)),
    )
    matrix = pairing_matrix_rows(
        matrix_scenario,
        bandwidth_mhz=float(cfg.get("matrix_bandwidth_mhz", 1.0)),
    )

    summary_csv = csv_dir / "cr_rsma_pairing_summary.csv"
    pairs_csv = csv_dir / "cr_rsma_pairing_pairs.csv"
    powers_csv = csv_dir / "cr_rsma_user_powers.csv"
    rate_csv = csv_dir / "cr_rsma_rate_feasibility.csv"
    step2_csv = csv_dir / "step2_candidate_pairs.csv"
    matrix_csv = csv_dir / "cr_rsma_pairing_matrix.csv"
    _write_csv(summary_csv, summary)
    _write_csv(pairs_csv, pairs)
    _write_csv(powers_csv, powers)
    _write_csv(rate_csv, rate_data)
    _write_csv(step2_csv, selected_step2)
    _write_csv(matrix_csv, matrix)

    plot_pairing_count(summary, plot_dir / "fig4_cr_rsma_pairing_count.png")
    plot_rate_feasibility(rate_points, plot_dir / "fig5_cr_rsma_rates.png")
    plot_pairing_matrix(
        matrix_scenario,
        plot_dir / "fig6_cr_rsma_pairing_matrix.png",
        bandwidth_mhz=float(cfg.get("matrix_bandwidth_mhz", 1.0)),
    )
    return summary_csv, pairs_csv, results


def summarize(results: list[ScenarioResult]) -> list[str]:
    rows = pairing_summary_rows(results)
    lines = ["CR-RSMA multi-user admission summary:"]
    for row in rows:
        if float(row["secondary_rate"]) not in (0.0, 1.0, 5.0):
            continue
        lines.append(
            "  "
            f"N(PU,SU)=({row['n_pu']},{row['n_su']}), "
            f"R0={float(row['primary_rate']):g}, Rs={float(row['secondary_rate']):g}: "
            f"mean_pairs={float(row['mean_pair_count']):.2f}"
        )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CR-RSMA Algorithm 1 multi-user admission.")
    parser.add_argument(
        "--config",
        default="configs/admission_cr_rsma_multiuser.yaml",
        help="YAML config path",
    )
    parser.add_argument(
        "--output-dir",
        default="results/admission_cr_rsma_multiuser",
        help="Directory for CR-RSMA admission outputs",
    )
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="Do not delete old files in the output directory before running",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    summary_csv, pairs_csv, results = run(config, Path(args.output_dir), clean=not args.keep_old)
    print(f"Wrote {summary_csv}")
    print(f"Wrote {pairs_csv}")
    print(f"Wrote {Path(args.output_dir) / 'plots'}")
    for line in summarize(results):
        print(line)


if __name__ == "__main__":
    main()
