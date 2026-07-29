"""Summarize a minimal OmniQuant smoke run.

This helper is intentionally lightweight: it parses OmniQuant's text logs, reports
per-layer reconstruction losses, reports any logged PPL values, and optionally
checks that the saved OmniQuant parameter checkpoint exists.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


LOSS_RE = re.compile(
    r"layer\s+(?P<layer>\d+)\s+iter\s+(?P<epoch>\d+)\s+loss:"
    r"(?:tensor\()? (?P<loss>[-+0-9.eE]+)",
    re.VERBOSE,
)
PPL_RE = re.compile(r"(?P<dataset>[A-Za-z0-9_.-]+)\s+:\s+(?P<ppl>[-+0-9.eE]+)")


def parse_logs(log_dir: Path) -> dict[str, object]:
    log_files = sorted(log_dir.glob("log_rank*.txt"))
    if not log_files:
        raise FileNotFoundError(f"No log_rank*.txt files found under {log_dir}")

    losses: dict[str, list[dict[str, float | int]]] = {}
    ppls: dict[str, float] = {}
    source_logs: list[str] = []

    for log_file in log_files:
        source_logs.append(str(log_file))
        text = log_file.read_text(encoding="utf-8", errors="replace")

        for match in LOSS_RE.finditer(text):
            layer = match.group("layer")
            losses.setdefault(layer, []).append(
                {
                    "epoch": int(match.group("epoch")),
                    "loss": float(match.group("loss")),
                }
            )

        for match in PPL_RE.finditer(text):
            ppls[match.group("dataset")] = float(match.group("ppl"))

    layer_summary = {}
    for layer, values in sorted(losses.items(), key=lambda item: int(item[0])):
        values = sorted(values, key=lambda item: int(item["epoch"]))
        first = float(values[0]["loss"])
        last = float(values[-1]["loss"])
        layer_summary[layer] = {
            "first_loss": first,
            "last_loss": last,
            "delta": last - first,
            "decreased": last < first,
            "points": values,
        }

    num_layers_decreased = sum(
        1 for values in layer_summary.values() if values["decreased"]
    )

    return {
        "logs": source_logs,
        "layers": layer_summary,
        "num_layers_with_losses": len(layer_summary),
        "num_layers_decreased": num_layers_decreased,
        "ppl": ppls,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--expect-params", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    summary = parse_logs(args.log_dir)

    if args.expect_params is not None:
        summary["expected_params"] = str(args.expect_params)
        summary["expected_params_exists"] = args.expect_params.exists()
        if not args.expect_params.exists():
            raise FileNotFoundError(args.expect_params)

    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)

    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
