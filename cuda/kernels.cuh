#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstddef>

namespace miniopc::cuda_detail {

__global__ void prepare_real_to_complex(const float* input,
                                        std::size_t input_width,
                                        std::size_t input_height,
                                        std::size_t padded_width,
                                        cufftComplex* output);

__global__ void multiply_complex(cufftComplex* left,
                                 const cufftComplex* right,
                                 std::size_t element_count);

__global__ void crop_normalize_and_square(const cufftComplex* convolved_field,
                                          std::size_t padded_width,
                                          std::size_t output_width,
                                          std::size_t output_height,
                                          std::size_t crop_x,
                                          std::size_t crop_y,
                                          float inverse_scale,
                                          float* intensity);

}  // namespace miniopc::cuda_detail
