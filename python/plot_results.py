#!/usr/bin/env python3
"""Create headless benchmark and OPC figures from MiniOPC-CUDA outputs."""

import argparse
import csv
import math
from pathlib import Path
from typing import List, Optional, Tuple


def load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Matplotlib is required. Install it in the plotting environment."
        ) from error
    return plt


def ensure_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def save_figure(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight")


def optional_number(text: Optional[str], column: str, row_number: int):
    if text is None or text.strip().lower() in {"", "na", "nan"}:
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(
            f"Invalid {column} value on CSV row {row_number}: {text}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {column} value on CSV row {row_number}")
    return value


def read_benchmark(path: Path):
    ensure_file(path, "Benchmark CSV")
    records = []
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        required = {"size", "cpu_ms", "cuda_ms", "speedup"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Benchmark CSV is missing columns: " + ", ".join(sorted(missing))
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                size = int(row["size"])
                cpu_ms = float(row["cpu_ms"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid size or cpu_ms value on CSV row {row_number}"
                ) from error
            cuda_ms = optional_number(row["cuda_ms"], "cuda_ms", row_number)
            speedup = optional_number(row["speedup"], "speedup", row_number)
            if size <= 0 or not math.isfinite(cpu_ms) or cpu_ms <= 0.0:
                raise ValueError(f"Invalid size or cpu_ms value on CSV row {row_number}")
            if cuda_ms is not None and cuda_ms <= 0.0:
                raise ValueError(f"CUDA runtime must be positive on CSV row {row_number}")
            if (cuda_ms is None) != (speedup is None):
                raise ValueError(
                    f"CUDA runtime and speedup must both be present or missing on row {row_number}"
                )
            if speedup is not None and speedup <= 0.0:
                raise ValueError(f"Speedup must be positive on CSV row {row_number}")
            records.append((size, cpu_ms, cuda_ms, speedup))
    if not records:
        raise ValueError(f"Benchmark CSV contains no data rows: {path}")
    records.sort(key=lambda record: record[0])
    return records


def configure_size_axis(axis, sizes: List[int]) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks(sizes)
    axis.set_xticklabels([str(size) for size in sizes])
    axis.set_xlabel("Square image size (pixels)")
    axis.grid(True, which="both", alpha=0.25)


def plot_benchmark(input_path: Path, output_directory: Optional[Path]) -> None:
    records = read_benchmark(input_path)
    destination = output_directory or input_path.parent
    runtime_path = destination / "benchmark_runtime.png"
    speedup_path = destination / "benchmark_speedup.png"
    sizes = [record[0] for record in records]
    cpu_times = [record[1] for record in records]
    cuda_records = [record for record in records if record[2] is not None]
    plt = load_pyplot()

    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    axis.plot(sizes, cpu_times, marker="o", linewidth=2, label="CPU direct")
    if cuda_records:
        axis.plot(
            [record[0] for record in cuda_records],
            [record[2] for record in cuda_records],
            marker="s",
            linewidth=2,
            label="CUDA/cuFFT end-to-end",
        )
    axis.set_yscale("log")
    axis.set_ylabel("Median runtime (ms)")
    axis.set_title("Optical simulation runtime")
    configure_size_axis(axis, sizes)
    axis.legend()
    save_figure(figure, runtime_path)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    if cuda_records:
        axis.plot(
            [record[0] for record in cuda_records],
            [record[3] for record in cuda_records],
            marker="o",
            linewidth=2,
            color="#2ca02c",
        )
        axis.axhline(1.0, color="0.45", linestyle="--", linewidth=1)
    else:
        axis.text(
            0.5,
            0.5,
            "CUDA timing is not available in this CSV",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_ylabel("Speedup (CPU / CUDA end-to-end)")
    axis.set_title("CUDA optical simulation speedup")
    configure_size_axis(axis, sizes)
    save_figure(figure, speedup_path)
    plt.close(figure)

    print(f"Wrote {runtime_path}")
    print(f"Wrote {speedup_path}")


def read_opc_history(path: Path) -> Tuple[List[int], List[float]]:
    ensure_file(path, "OPC history CSV")
    iterations = []
    mismatch_rates = []
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        required = {"iteration", "mismatch_rate"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "OPC history CSV is missing columns: " + ", ".join(sorted(missing))
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                iteration = int(row["iteration"])
                mismatch_rate = float(row["mismatch_rate"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid OPC history row {row_number}") from error
            if (
                iteration < 0
                or not math.isfinite(mismatch_rate)
                or mismatch_rate < 0.0
                or mismatch_rate > 1.0
            ):
                raise ValueError(f"Invalid OPC history row {row_number}")
            iterations.append(iteration)
            mismatch_rates.append(mismatch_rate)
    if not iterations:
        raise ValueError(f"OPC history CSV contains no data rows: {path}")
    return iterations, mismatch_rates


def plot_opc_convergence(input_path: Path, output_path: Optional[Path]) -> None:
    iterations, mismatch_rates = read_opc_history(input_path)
    destination = output_path or input_path.parent / "opc_convergence.png"
    plt = load_pyplot()
    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    axis.plot(iterations, mismatch_rates, marker="o", linewidth=2)
    axis.set_xlabel("OPC iteration")
    axis.set_ylabel("Mismatch rate")
    axis.set_title("OPC convergence")
    axis.grid(True, alpha=0.25)
    axis.set_xticks(iterations)
    save_figure(figure, destination)
    plt.close(figure)
    print(f"Wrote {destination}")


def read_ascii_pgm(path: Path):
    ensure_file(path, "PGM image")
    tokens = []
    for line in path.read_text(encoding="ascii").splitlines():
        tokens.extend(line.split("#", 1)[0].split())
    if len(tokens) < 4 or tokens[0] != "P2":
        raise ValueError(f"Expected an ASCII P2 PGM file: {path}")
    try:
        width, height, maximum = map(int, tokens[1:4])
        pixels = [int(token) for token in tokens[4:]]
    except ValueError as error:
        raise ValueError(f"PGM contains a non-integer value: {path}") from error
    if width <= 0 or height <= 0 or maximum <= 0:
        raise ValueError(f"PGM header contains an invalid dimension or range: {path}")
    if len(pixels) != width * height:
        raise ValueError(
            f"PGM pixel count does not match {width} x {height}: {path}"
        )
    if any(pixel < 0 or pixel > maximum for pixel in pixels):
        raise ValueError(f"PGM pixel is outside the declared range: {path}")
    return [
        [pixels[y * width + x] / maximum for x in range(width)]
        for y in range(height)
    ]


def plot_opc_comparison(input_directory: Path, output_path: Optional[Path]) -> None:
    panels = [
        ("Target", "target.pgm"),
        ("Initial mask", "initial_mask.pgm"),
        ("Before OPC print", "before_opc_printed.pgm"),
        ("Optimized mask", "optimized_mask.pgm"),
        ("After OPC print", "after_opc_printed.pgm"),
    ]
    images = [
        (title, read_ascii_pgm(input_directory / filename))
        for title, filename in panels
    ]
    destination = output_path or input_directory / "opc_comparison.png"
    plt = load_pyplot()
    figure, axes = plt.subplots(1, len(images), figsize=(15, 3.2))
    for axis, (title, image) in zip(axes, images):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout(pad=0.6)
    save_figure(figure, destination)
    plt.close(figure)
    print(f"Wrote {destination}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create headless plots from MiniOPC-CUDA output files."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    benchmark = subparsers.add_parser(
        "benchmark", help="Plot benchmark runtime and speedup"
    )
    benchmark.add_argument("csv", type=Path, help="Benchmark CSV file")
    benchmark.add_argument(
        "--output-dir", type=Path, help="Output directory (default: CSV directory)"
    )

    convergence = subparsers.add_parser(
        "opc-convergence", help="Plot mismatch rate versus OPC iteration"
    )
    convergence.add_argument("csv", type=Path, help="opc_history.csv file")
    convergence.add_argument(
        "--output", type=Path, help="Output PNG (default: opc_convergence.png)"
    )

    comparison = subparsers.add_parser(
        "opc-comparison", help="Combine OPC PGM outputs into one figure"
    )
    comparison.add_argument("directory", type=Path, help="Directory containing PGM files")
    comparison.add_argument(
        "--output", type=Path, help="Output PNG (default: opc_comparison.png)"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.mode == "benchmark":
            plot_benchmark(args.csv, args.output_dir)
        elif args.mode == "opc-convergence":
            plot_opc_convergence(args.csv, args.output)
        else:
            plot_opc_comparison(args.directory, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"plot_results.py error: {error}") from error


if __name__ == "__main__":
    main()
