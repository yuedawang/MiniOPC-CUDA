#include "miniopc/metrics.hpp"

#include <cmath>
#include <stdexcept>

namespace miniopc {

namespace {

void validate_matching_dimensions(const Image& reference, const Image& candidate) {
    if (reference.width() != candidate.width() || reference.height() != candidate.height()) {
        throw std::invalid_argument("Images must have matching dimensions");
    }
}

}  // namespace

std::size_t count_active_pixels(const Image& image, float threshold) {
    std::size_t count = 0;
    for (float value : image.data()) {
        if (value >= threshold) {
            ++count;
        }
    }
    return count;
}

float mean_squared_error(const Image& reference, const Image& candidate) {
    validate_matching_dimensions(reference, candidate);
    if (reference.data().empty()) {
        return 0.0F;
    }

    double squared_error_sum = 0.0;
    for (std::size_t index = 0; index < reference.data().size(); ++index) {
        const double difference = static_cast<double>(reference.data()[index]) -
                                  static_cast<double>(candidate.data()[index]);
        squared_error_sum += difference * difference;
    }
    return static_cast<float>(squared_error_sum /
                              static_cast<double>(reference.data().size()));
}

float mean_absolute_error(const Image& reference, const Image& candidate) {
    validate_matching_dimensions(reference, candidate);
    if (reference.data().empty()) {
        return 0.0F;
    }

    double absolute_error_sum = 0.0;
    for (std::size_t index = 0; index < reference.data().size(); ++index) {
        absolute_error_sum += std::abs(static_cast<double>(reference.data()[index]) -
                                       static_cast<double>(candidate.data()[index]));
    }
    return static_cast<float>(absolute_error_sum /
                              static_cast<double>(reference.data().size()));
}

float binary_mismatch_rate(const Image& reference,
                           const Image& candidate,
                           float binary_threshold) {
    validate_matching_dimensions(reference, candidate);
    if (!std::isfinite(binary_threshold)) {
        throw std::invalid_argument("Binary threshold must be finite");
    }
    if (reference.data().empty()) {
        return 0.0F;
    }

    std::size_t mismatch_count = 0;
    for (std::size_t index = 0; index < reference.data().size(); ++index) {
        const bool reference_active = reference.data()[index] >= binary_threshold;
        const bool candidate_active = candidate.data()[index] >= binary_threshold;
        if (reference_active != candidate_active) {
            ++mismatch_count;
        }
    }
    return static_cast<float>(mismatch_count) /
           static_cast<float>(reference.data().size());
}

}  // namespace miniopc
