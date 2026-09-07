# MiniOPC-CUDA

MiniOPC-CUDA v0.1.0 is a lightweight educational computational lithography project built with C++17 and CUDA C++. It demonstrates a CPU reference optical model, a CUDA/cuFFT implementation of the same model, and a simplified iterative pixel-based OPC loop suitable for learning, numerical validation, and reproducible HPC experiments.

NVIDIA cuLitho inspired the project direction. MiniOPC-CUDA is a separate, cuLitho-inspired exploration and does not use NVIDIA cuLitho APIs. It is not an industrial OPC engine or a physically accurate semiconductor process simulator.

## Key features

- C++17 CPU reference using direct spatial convolution
- CUDA C++ backend using cuFFT-based linear convolution
- FFT-friendly zero-padding heuristic
- Normalized Gaussian optical kernel and threshold resist model
- Grayscale computational mask with iterative local mismatch correction
- CPU/CUDA optical validation and OPC consistency tests
- Reproducible end-to-end benchmark driver and CSV output
- Dependency-free ASCII PGM output and headless Matplotlib visualization
- CMake builds for CPU-only systems and Linux CUDA/HPC environments

## Architecture

```text
Target layout
    |
    v
Initial mask (target copy)
    |
    v
Optical simulation
    |-- CPU: direct spatial convolution
    `-- CUDA: cuFFT linear convolution
    |
    v
Threshold resist
    |
    v
Printed pattern
    |
    v
Binary mismatch against target
    |
    v
Local mismatch feedback + grayscale mask update
    |
    `---- repeat ----> Optimized mask
```

Both optical backends use the same host-generated, truncated, normalized Gaussian kernel. The convolved field is squared to form aerial intensity, the threshold resist produces a binary print, and the OPC loop optimizes binary mismatch rate.

## Example OPC result

The default 128 x 128 demonstration starts with the binary target as its mask. The optimizer keeps a grayscale computational mask, averages local `target - printed` feedback, updates mask pixels, and clamps them to `[0, 1]`.

| Metric | Verified result |
|---|---:|
| Initial mismatch rate | 0.001831055 |
| Final mismatch rate | 0.0006103516 |
| Relative reduction | approximately 66.67% |

Default settings are 12 iterations, learning rate 0.25, correction radius 1, Gaussian sigma 2.0, kernel radius 6, and resist threshold 0.25. These are pixel-level mismatch results without physical units; the reduction is not an EPE measurement.

The comparison figure shows the target, initial mask, printed pattern before OPC, optimized grayscale mask, and printed pattern after OPC.

![Target, masks, and printed patterns before and after OPC](docs/images/opc_comparison.png)

Residual corner rounding remains because the current optimizer minimizes binary mismatch rather than geometric edge-placement error.

The convergence figure tracks the mismatch rate from the initial evaluation through the iterative mask updates.

![OPC mismatch-rate convergence over the optimization iterations](docs/images/opc_convergence.png)

## CPU/GPU validation

The CUDA optical validation uses a deterministic 33 x 31 layout with asymmetric edge pixels and extra FFT padding. The latest validated results after enabling FFT-friendly padding were:

| Check | Verified value |
|---|---:|
| CPU/CUDA maximum absolute error | 2.98023e-07 |
| CPU/CUDA mean absolute error | 9.60558e-09 |
| CUDA repeat maximum absolute error | 0 |

The CPU/CUDA OPC consistency test reported matching results:

| Backend | Initial mismatch | Final mismatch |
|---|---:|---:|
| CPU | 0.00732422 | 0.00244141 |
| CUDA | 0.00732422 | 0.00244141 |

Current test coverage includes image, layout, optics, resist, and metrics smoke tests; FFT-size helper tests; a deterministic CPU OPC test; CUDA optical numerical validation; and CPU/CUDA OPC consistency validation. This is focused release coverage, not exhaustive testing.

## A100 optical benchmark

These measured medians are from one NVIDIA A100-SXM4-80GB allocated through Slurm, using CUDA Toolkit 12.6, NVIDIA driver 570.158.01, GCC 8.5.0, CMake 3.26.5, and SM80. They characterize that system and should not be generalized to every GPU or platform.

Benchmark settings: Gaussian sigma 2.0, kernel radius 6, two CUDA warm-up calls per size, seven measured repetitions, and median as the primary statistic.

| Size | CPU median (ms) | CUDA end-to-end median (ms) | Speedup |
|---:|---:|---:|---:|
| 128 x 128 | 10.638 | 2.063 | 5.16x |
| 256 x 256 | 42.898 | 2.021 | 21.22x |
| 512 x 512 | 173.445 | 3.093 | 56.07x |
| 1024 x 1024 | 697.300 | 6.229 | 111.95x |
| 2048 x 2048 | 2791.967 | 12.308 | 226.84x |

The runtime figure compares the measured CPU direct-convolution medians with the complete CUDA/cuFFT end-to-end medians across the tested image sizes.

![CPU and CUDA end-to-end optical simulation median runtimes](docs/images/benchmark_runtime.png)

The speedup figure plots the corresponding CPU-median-to-CUDA-median ratio for each size.

![Measured CPU-to-CUDA optical simulation speedup](docs/images/benchmark_speedup.png)

CPU time is measured with `std::chrono::steady_clock`. CUDA time is end-to-end host timing of the complete synchronous CUDA optical call, including allocations, host/device transfers, cuFFT plan creation and destruction, FFT execution, CUDA kernels, result copy, and cleanup. It is not kernel-only timing.

The speedup compares two implemented algorithms: the CPU reference uses direct spatial convolution, while the CUDA backend uses FFT-based convolution. It therefore demonstrates the combined benefit of algorithm choice and GPU acceleration, not a pure hardware comparison of identical CPU and GPU kernels. The checked-in median data is in [`results/release/benchmark.csv`](results/release/benchmark.csv).

## Build

Requirements are CMake 3.21 or newer and a C++17 compiler. A CUDA build also requires a compatible CUDA Toolkit and GPU. Python 3 plus Matplotlib is optional and used only for plotting.

### CPU-only

```bash
cmake -S . -B build \
  -DMINIOPC_ENABLE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON

cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### CUDA / Linux HPC

On module-based HPC systems, load the site-provided CUDA environment first. The following command is only an example; module names differ between clusters.

```bash
module load cuda/12.6

cmake -S . -B build-cuda \
  -DMINIOPC_ENABLE_CUDA=ON \
  -DMINIOPC_CUDA_ARCHITECTURES=80 \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON

cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

Set `MINIOPC_CUDA_ARCHITECTURES` for the target GPU. The helper `scripts/build_hpc.sh` performs the CUDA configure and build steps after the environment has been loaded.

## Demo usage

```bash
# CPU optical demo
./build/miniopc_demo --backend cpu --output output-cpu

# CUDA optical demo
./build-cuda/miniopc_demo --backend cuda --output output-cuda

# CPU OPC
./build/miniopc_demo --backend cpu --opc --output output-opc-cpu

# CUDA OPC
./build-cuda/miniopc_demo --backend cuda --opc --output output-opc-cuda
```

Optical mode writes `target.pgm`, `aerial.pgm`, and `printed.pgm`. OPC mode writes the target, initial and optimized masks, aerial and printed results before and after OPC, and `opc_history.csv`. PGM files use the ASCII `P2` format.

## Benchmark usage

The release conditions can be reproduced with:

```bash
./scripts/run_benchmark.sh \
  --build-dir build-cuda \
  --results-dir results/benchmark \
  --sizes 128,256,512,1024,2048 \
  --iterations 7
```

The driver performs an untimed CPU reference call and CUDA numerical check, two CUDA warm-up calls, then the requested measured repetitions. It writes `benchmark.csv`; unavailable CUDA values are recorded as `NA`, never as zero or synthetic timings.

## Visualization

The plotting script uses Matplotlib's non-interactive `Agg` backend and needs neither NumPy nor Pandas.

```bash
python3 python/plot_results.py benchmark results/benchmark/benchmark.csv \
  --output-dir results/benchmark

./build-cuda/miniopc_demo --backend cuda --opc --output results/opc
python3 python/plot_results.py opc-convergence results/opc/opc_history.csv \
  --output results/opc/opc_convergence.png
python3 python/plot_results.py opc-comparison results/opc \
  --output results/opc/opc_comparison.png
```

These commands generate `benchmark_runtime.png`, `benchmark_speedup.png`, `opc_convergence.png`, and `opc_comparison.png`. Generated figures are not embedded here until the verified release images are committed, avoiding broken or unverified image links.

## Project structure

```text
apps/          Command-line demonstration
benchmarks/    Reproducible optical benchmark
cuda/          CUDA kernels and cuFFT optical backend
include/       Public C++ headers
python/        Plotting and post-processing
results/       Selected versioned release data; other results are ignored
scripts/       Linux/HPC build and benchmark helpers
src/           CPU reference, OPC, metrics, layout, and PGM I/O
tests/         CPU, FFT helper, and CUDA validation tests
```

## Technical notes and limitations

For each dimension, the CUDA backend first computes the required linear-convolution extent:

```text
required = image_size + kernel_size - 1
```

It then selects the smallest size greater than or equal to `required` whose prime factors are limited to 2, 3, 5, and 7. Examples are 140 -> 140, 268 -> 270, 524 -> 525, 1036 -> 1050, and 2060 -> 2100. This is a simple FFT-friendly heuristic, not a claim of globally optimal cuFFT planning.

The model deliberately remains limited: it uses a simplified Gaussian optical model, a threshold resist approximation, and pixel-based grayscale OPC. It has no EPE-based optimization, partial coherence, rigorous electromagnetic mask model, process variation modeling, CUDA streams, persistent GPU buffers, cuFFT plan caching, or multi-GPU support. No industrial or production-level lithography accuracy is claimed.

## Roadmap

Possible learning and development directions include EPE-based metrics and segment-based OPC, more realistic optical models, cuFFT plan and device-buffer reuse, CUDA profiling and memory optimization, process-window simulation, ILT exploration, and multi-GPU/domain decomposition. These are ideas rather than commitments to a release schedule.

## License

MiniOPC-CUDA is released under the [MIT License](LICENSE).
