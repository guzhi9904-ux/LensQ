"""Summarize LensQ trajectory diagnostic runs.

Example:

python scripts/lensq/summarize_trajectory.py \
  --run W3A16=log/lensq_diag/opt-1.3b/omni_w3a16_lwc_let_n64_e10_traj_tuned50 \
  --run W4A4=log/lensq_diag/opt-1.3b/omni_w4a4_lwc_let_n64_e10_traj_tuned50
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run in NAME=DIR format. DIR must contain summary.json and trajectory_summary.json.",
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Optional CSV path for the summary table.",
    )
    return parser.parse_args()


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"--run must use NAME=DIR format: {value}")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty run name in {value}")
    return name, Path(path)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_layer_stats(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = {"layer": int(row["layer"])}
            for key, value in row.items():
                if key != "layer":
                    parsed[key] = float(value)
            rows.append(parsed)
    return rows


def avg(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def band_avg(rows: list[dict[str, Any]], lo: int, hi: int, key: str) -> float | None:
    return avg([row[key] for row in rows if lo <= int(row["layer"]) <= hi and key in row])


def drop_count_before(hist: dict[str, int], layer: int) -> int:
    total = 0
    for key, count in hist.items():
        if key == "none":
            continue
        if int(key) <= layer:
            total += int(count)
    return total


def summarize_run(name: str, path: Path) -> dict[str, Any]:
    summary = read_json(path / "summary.json")
    traj = read_json(path / "trajectory_summary.json")
    layer_stats = read_layer_stats(path / "trajectory_layer_stats.csv")

    groups = traj["groups"]
    all_group = groups["all"]
    topk = int(traj["topk"])
    drop_key = f"any_fp_top1_drop_from_target_top{topk}"
    drop_group = groups[drop_key]
    hist = traj[f"first_fp_top1_drop_from_target_top{topk}_histogram"]
    total = int(traj["num_diagnostic_tokens"])
    final = summary["final_metrics"]

    return {
        "run": name,
        "dir": str(path),
        "tokens": total,
        "final_ce_target": final.get("final_ce_target"),
        "final_kl": final.get("final_kl_fp_to_target"),
        "final_top10_overlap": final.get("final_top10_overlap"),
        "final_hidden_mse": final.get("final_hidden_mse"),
        "ce_delta_all": all_group.get("final_ce_delta"),
        "mean_traj_kl": all_group.get("mean_kl_fp_to_target"),
        "top1_agreement": all_group.get("top1_agreement_rate"),
        "top10_drop_count": drop_group.get("count"),
        "top10_drop_rate": drop_group.get("count") / total if total else None,
        "top10_drop_ce_delta": drop_group.get("final_ce_delta"),
        "drop_le_12": drop_count_before(hist, 12),
        "drop_le_16": drop_count_before(hist, 16),
        "drop_le_20": drop_count_before(hist, 20),
        "drop_le_23": drop_count_before(hist, 23),
        "late_top10_keep_19_23": band_avg(
            layer_stats, 19, 23, f"fp_top1_in_target_top{topk}"
        ),
        "late_rank_19_23": band_avg(layer_stats, 19, 23, "fp_top1_rank_in_target"),
        "late_kl_19_23": band_avg(layer_stats, 19, 23, "kl_fp_to_target"),
    }


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def print_markdown(rows: list[dict[str, Any]]) -> None:
    columns = [
        "run",
        "final_ce_target",
        "final_kl",
        "ce_delta_all",
        "mean_traj_kl",
        "top1_agreement",
        "top10_drop_count",
        "top10_drop_rate",
        "top10_drop_ce_delta",
        "drop_le_12",
        "drop_le_16",
        "drop_le_20",
        "late_top10_keep_19_23",
        "late_rank_19_23",
        "late_kl_19_23",
    ]
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        print("| " + " | ".join(fmt(row.get(col)) for col in columns) + " |")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = sorted({key for row in rows for key in row.keys()})
    if "run" in columns:
        columns.remove("run")
        columns.insert(0, "run")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = [summarize_run(*parse_run(run)) for run in args.run]
    print_markdown(rows)
    if args.output_csv:
        write_csv(Path(args.output_csv), rows)


if __name__ == "__main__":
    main()
