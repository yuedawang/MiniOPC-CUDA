#pragma once

#include "miniopc/image.hpp"

namespace miniopc {

Image apply_threshold_resist(const Image& intensity, float threshold);

}  // namespace miniopc