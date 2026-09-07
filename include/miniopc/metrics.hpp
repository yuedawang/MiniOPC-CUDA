#pragma once

#include "miniopc/image.hpp"

#include <cstddef>

namespace miniopc {

std::size_t count_active_pixels(const Image& image, float threshold = 0.5F);
float mean_squared_error(const Image& reference, const Image& candidate);
float mean_absolute_error(const Image& reference, const Image& candidate);
// Values greater than or equal to binary_threshold are interpreted as active.
float binary_mismatch_rate(const Image& reference,
                           const Image& candidate,
                           float binary_threshold = 0.5F);

}  // namespace miniopc
