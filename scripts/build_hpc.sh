#!/usr/bin/env bash
set -euo pipefail

# Load the CUDA module required by your cluster before running this script.
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_directory="${MINIOPC_BUILD_DIRECTORY:-${repository_root}/build-cuda}"
cuda_architectures="${MINIOPC_CUDA_ARCHITECTURES:-80}"

cmake -S "${repository_root}" -B "${build_directory}" \
    -DMINIOPC_ENABLE_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    "-DMINIOPC_CUDA_ARCHITECTURES=${cuda_architectures}" \
    "$@"
cmake --build "${build_directory}" --parallel "$(nproc)"
