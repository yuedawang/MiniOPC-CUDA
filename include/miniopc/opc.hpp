#pragma once

#include "miniopc/image.hpp"
#include "miniopc/optics.hpp"

#include <cstddef>
#include <vector>

namespace miniopc {

enum class OpticalBackend {
    Cpu,
    Cuda,
};

struct OpcConfig {
    std::size_t iterations = 12;
    float learning_rate = 0.25F;
    std::size_t correction_radius = 1;
    float convergence_tolerance = 0.0F;
};

struct OpcResult {
    Image optimized_mask;
    std::vector<float> mismatch_history;
    float initial_mismatch_rate = 0.0F;
    float final_mismatch_rate = 0.0F;
    std::size_t iterations_executed = 0;
};

// Uses the binary target itself as the initial computational mask.
OpcResult run_opc(const Image& target,
                  const GaussianOpticsConfig& optics_config,
                  float resist_threshold,
                  const OpcConfig& opc_config = OpcConfig{},
                  OpticalBackend backend = OpticalBackend::Cpu);

// The initial mask may be grayscale, but every value must be in [0, 1].
OpcResult run_opc(const Image& target,
                  const Image& initial_mask,
                  const GaussianOpticsConfig& optics_config,
                  float resist_threshold,
                  const OpcConfig& opc_config = OpcConfig{},
                  OpticalBackend backend = OpticalBackend::Cpu);

}  // namespace miniopc
