#pragma once

#include "miniopc/image.hpp"

#include <cstddef>

namespace miniopc {

struct GaussianOpticsConfig {
    float sigma = 2.0F;
    std::size_t kernel_radius = 6;
};

Image make_gaussian_kernel(const GaussianOpticsConfig& config);
// Samples outside the mask are treated as zero during direct convolution.
Image simulate_optics_cpu(const Image& mask,
                          const GaussianOpticsConfig& config = GaussianOpticsConfig{});

#ifdef MINIOPC_ENABLE_CUDA
Image simulate_optics_cuda(const Image& mask,
                           const GaussianOpticsConfig& config = GaussianOpticsConfig{});
bool cuda_device_available();
#endif

}  // namespace miniopc
