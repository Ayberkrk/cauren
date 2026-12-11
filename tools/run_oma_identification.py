from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cauren_physics.fe_reference_model import ShearBuildingModel, model_consistency
from cauren_physics.oma import compare_to_baseline, identify_modal_parameters
from cauren_physics.timoshenko_adapter import identify_multichannel


def load_vibration_columns(path: Path, columns: Sequence[str]) -> list[list[float]]:
    """Load selected vibration columns in the requested channel-major order."""
    requested = list(columns)
    if not requested:
        raise SystemExit(f"{path}: at least one vibration column is required.")
    if len(set(requested)) != len(requested):
        raise SystemExit(f"{path}: vibration columns must be unique.")
    values = [[] for _ in requested]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            header = []
        missing = [column for column in requested if column not in header]
        if missing:
            raise SystemExit(f"{path}: column(s) {missing!r} not found. Available columns: {header}")
        ambiguous = [column for column in requested if header.count(column) > 1]
        if ambiguous:
            raise SystemExit(
                f"{path}:{reader.line_num}: column(s) {ambiguous!r} appear more than once in the CSV header."
            )
        indices = [header.index(column) for column in requested]
        for row in reader:
            if not row:
                raise SystemExit(f"{path}:{reader.line_num}: empty vibration sample row.")
            for output_index, (column, source_index) in enumerate(zip(requested, indices)):
                raw = row[source_index].strip() if source_index < len(row) else ""
                if not raw:
                    raise SystemExit(f"{path}:{reader.line_num}: column '{column}' has an empty sample.")
                try:
                    value = float(raw)
                except ValueError:
                    raise SystemExit(
                        f"{path}:{reader.line_num}: column '{column}' has non-numeric value {raw!r}. "
                        "A vibration series must be numeric throughout."
                    ) from None
                if not math.isfinite(value):
                    raise SystemExit(
                        f"{path}:{reader.line_num}: column '{column}' has non-finite value {raw!r}."
                    )
                values[output_index].append(value)
    if not values[0]:
        raise SystemExit(f"{path}: column(s) {requested!r} contained no numeric samples.")
    return values


def load_vibration_series(path: Path, column: str) -> list[float]:
    return load_vibration_columns(path, [column])[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run single-channel peak-picking OMA or multi-channel FDD. FE frequencies are "
            "reported as model consistency only, not used as a drift baseline or damage verdict."
        )
    )
    parser.add_argument("--input-csv", required=True, help="CSV file with a time-series column.")
    input_columns = parser.add_mutually_exclusive_group()
    input_columns.add_argument("--column", default=None, help="Single signal column, default: value.")
    input_columns.add_argument("--columns", nargs="+", default=None, help="Two or more channel columns for Timoshenko FDD.")
    parser.add_argument("--sampling-hz", type=float, required=True, help="Sample rate the series was recorded at.")
    parser.add_argument("--max-modes", type=int, default=3, help="Maximum number of modes to report.")
    parser.add_argument(
        "--min-prominence-ratio",
        type=float,
        default=0.15,
        help="Minimum peak power relative to the spectrum max to count as a mode.",
    )
    parser.add_argument(
        "--baseline-frequencies-hz",
        nargs="*",
        type=float,
        default=None,
        help="Measured baseline frequencies (Hz) for drift comparison. FE model frequencies never replace this baseline.",
    )
    parser.add_argument("--fe-story-masses-kg", nargs="+", type=float, default=None)
    parser.add_argument("--fe-story-stiffness-n-per-m", nargs="+", type=float, default=None)
    parser.add_argument("--warn-pct", type=float, default=5.0)
    parser.add_argument("--alarm-pct", type=float, default=10.0)
    parser.add_argument("--output-path", default=None, help="Optional path to write the JSON report to.")
    args = parser.parse_args()

    if args.columns is not None and len(args.columns) < 2:
        parser.error("--columns requires at least two columns")
    if (args.fe_story_masses_kg is None) != (args.fe_story_stiffness_n_per_m is None):
        parser.error("--fe-story-masses-kg and --fe-story-stiffness-n-per-m must be supplied together")
    if (
        args.fe_story_masses_kg is not None
        and len(args.fe_story_masses_kg) != len(args.fe_story_stiffness_n_per_m)
    ):
        parser.error("FE story masses and stiffnesses must have equal lengths")

    if args.columns is not None:
        channel_columns = list(args.columns)
        channel_data = load_vibration_columns(Path(args.input_csv), channel_columns)
        result = identify_multichannel(
            channel_data,
            args.sampling_hz,
            channel_ids=channel_columns,
            max_modes=args.max_modes,
            min_prominence_ratio=args.min_prominence_ratio,
        )
        if result is None:
            raise SystemExit("multi-channel FDD requires timoshenko-engine 2.0 or newer")
    else:
        series = load_vibration_series(Path(args.input_csv), args.column or "value")
        result = identify_modal_parameters(
            series,
            args.sampling_hz,
            max_modes=args.max_modes,
            min_prominence_ratio=args.min_prominence_ratio,
        )

    report: dict = {"oma_result": result.to_dict()}
    if args.baseline_frequencies_hz:
        drift = compare_to_baseline(
            result,
            args.baseline_frequencies_hz,
            warn_pct=args.warn_pct,
            alarm_pct=args.alarm_pct,
        )
        report["oma_frequency_drift"] = drift.to_dict()
    if args.fe_story_masses_kg is not None:
        model = ShearBuildingModel(
            story_masses_kg=tuple(args.fe_story_masses_kg),
            story_stiffness_n_per_m=tuple(args.fe_story_stiffness_n_per_m),
        )
        report["fe_model_consistency"] = model_consistency(model, result)

    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output_path:
        Path(args.output_path).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
