#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace miniopc::detail {

inline std::size_t checked_linear_convolution_extent(std::size_t image_extent,
                                                     std::size_t kernel_extent) {
    if (image_extent == 0 || kernel_extent == 0) {
        throw std::invalid_argument("Linear convolution extents must be greater than zero");
    }
    if (image_extent >
        std::numeric_limits<std::size_t>::max() - (kernel_extent - 1)) {
        throw std::invalid_argument("Linear convolution extent is too large");
    }
    return image_extent + kernel_extent - 1;
}

inline bool is_fft_friendly_size(std::size_t size) noexcept {
    if (size == 0) {
        return false;
    }

    constexpr std::size_t allowed_factors[] = {2, 3, 5, 7};
    for (const std::size_t factor : allowed_factors) {
        while (size % factor == 0) {
            size /= factor;
        }
    }
    return size == 1;
}

inline std::size_t next_fft_friendly_size(std::size_t required) {
    if (required == 0) {
        throw std::invalid_argument("Required FFT extent must be greater than zero");
    }

    for (std::size_t candidate = required;; ++candidate) {
        if (is_fft_friendly_size(candidate)) {
            return candidate;
        }
        if (candidate == std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("FFT extent is too large");
        }
    }
}

}  // namespace miniopc::detail
