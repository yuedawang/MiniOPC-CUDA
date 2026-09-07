#include "miniopc/resist.hpp"

#include <cmath>
#include <stdexcept>

namespace miniopc {

Image apply_threshold_resist(const Image& intensity, float threshold) {
    if (!std::isfinite(threshold)) {
        throw std::invalid_argument("Resist threshold must be finite");
    }

    Image resist(intensity.width(), intensity.height());
    for (std::size_t y = 0; y < intensity.height(); ++y) {
        for (std::size_t x = 0; x < intensity.width(); ++x) {
            resist.at(x, y) = intensity.at(x, y) >= threshold ? 1.0F : 0.0F;
        }
    }
    return resist;
}

}  // namespace miniopc
