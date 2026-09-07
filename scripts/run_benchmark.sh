#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_directory="${MINIOPC_BUILD_DIRECTORY:-${repository_root}/build-cuda}"
results_directory="${MINIOPC_RESULTS_DIRECTORY:-${repository_root}/results/benchmark}"
benchmark_arguments=()

while (($# > 0)); do
    case "$1" in
        --build-dir)
            if (($# < 2)); then
                echo "Missing value for --build-dir" >&2
                exit 2
            fi
            build_directory="$2"
            shift 2
            ;;
        --results-dir)
            if (($# < 2)); then
                echo "Missing value for --results-dir" >&2
                exit 2
            fi
            results_directory="$2"
            shift 2
            ;;
        *)
            benchmark_arguments+=("$1")
            shift
            ;;
    esac
done

benchmark_executable="${build_directory}/miniopc_benchmark"
benchmark_csv="${results_directory}/benchmark.csv"

if [[ ! -x "${benchmark_executable}" ]]; then
    echo "Benchmark executable not found or not executable: ${benchmark_executable}" >&2
    echo "Build it first or pass --build-dir <directory>." >&2
    exit 1
fi

mkdir -p "${results_directory}"
"${benchmark_executable}" "${benchmark_arguments[@]}" --output "${benchmark_csv}"

echo "Benchmark results written to ${benchmark_csv}"
echo "Plot with: python3 ${repository_root}/python/plot_results.py benchmark ${benchmark_csv} --output-dir ${results_directory}"
