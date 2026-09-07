# MiniOPC-CUDA v0.1.0

MiniOPC-CUDA's first public release provides a compact educational implementation of a simplified computational lithography pipeline.

## Highlights

- C++17 CPU reference optics using direct spatial convolution
- CUDA C++ optical backend using cuFFT linear convolution and FFT-friendly padding
- Threshold resist model and simplified iterative grayscale pixel-based OPC
- CPU/CUDA optical numerical validation and CPU/CUDA OPC consistency validation
- Reproducible end-to-end A100 benchmark with CSV output
- ASCII PGM export and headless Matplotlib plots for benchmark and OPC results
- CMake and Linux HPC helper scripts

The verified CUDA optical test reported a maximum absolute error of `2.98023e-07`, a mean absolute error of `9.60558e-09`, and zero maximum repeat error relative to the repeated CUDA result. The default OPC demonstration reduced binary mismatch from `0.001831055` to `0.0006103516`, approximately 66.67%.

The release benchmark was measured on one NVIDIA A100-SXM4-80GB with CUDA Toolkit 12.6. CUDA measurements are end-to-end synchronous call times, and the reported speedups combine FFT algorithm choice with GPU acceleration because the CPU reference uses direct convolution.

## Known limitations

This release uses a simplified Gaussian optical model, threshold resist, and pixel-based grayscale correction. It does not implement EPE-based optimization, partial coherence, rigorous electromagnetic mask modeling, process variation, persistent CUDA buffers, cuFFT plan caching, CUDA streams, or multi-GPU execution. It is not an industrial OPC engine, does not claim production lithography accuracy, and does not use NVIDIA cuLitho APIs.
