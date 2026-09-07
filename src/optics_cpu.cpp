#include "miniopc/optics.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace miniopc {

Image make_gaussian_kernel(const GaussianOpticsConfig& config) {
    if (!std::isfinite(config.sigma) || config.sigma <= 0.0F) {
        throw std::invalid_argument("Gaussian sigma must be finite and greater than zero");
    }
    if (config.kernel_radius == 0) {
        throw std::invalid_argument("Gaussian kernel radius must be greater than zero");
    }
    if (config.kernel_radius > (std::numeric_limits<std::size_t>::max() - 1) / 2) {
        throw std::invalid_argument("Gaussian kernel radius is too large");
    }

    const std::size_t kernel_size = 2 * config.kernel_radius + 1;
    Image kernel(kernel_size, kernel_size);
    const double sigma = static_cast<double>(config.sigma);
    const double denominator = 2.0 * sigma * sigma;
    double sum = 0.0;

    for (std::size_t y = 0; y < kernel_size; ++y) {
        for (std::size_t x = 0; x < kernel_size; ++x) {
            const double offset_x = static_cast<double>(x) -
                                    static_cast<double>(config.kernel_radius);
            const double offset_y = static_cast<double>(y) -
                                    static_cast<double>(config.kernel_radius);
            const float value = static_cast<float>(
                std::exp(-(offset_x * offset_x + offset_y * offset_y) / denominator));
            kernel.at(x, y) = value;
            sum += static_cast<double>(value);
        }
    }

    for (float& value : kernel.data()) {
        value = static_cast<float>(static_cast<double>(value) / sum);
    }
    return kernel;
}

Image simulate_optics_cpu(const Image& mask, const GaussianOpticsConfig& config) {
    const Image kernel = make_gaussian_kernel(config);
    Image intensity(mask.width(), mask.height());
    const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(config.kernel_radius);

    for (std::size_t y = 0; y < mask.height(); ++y) {
        for (std::size_t x = 0; x < mask.width(); ++x) {
            float field = 0.0F;
            for (std::size_t kernel_y = 0; kernel_y < kernel.height(); ++kernel_y) {
                const std::ptrdiff_t image_y = static_cast<std::ptrdiff_t>(y) +
                                               static_cast<std::ptrdiff_t>(kernel_y) - radius;
                if (image_y < 0 || image_y >= static_cast<std::ptrdiff_t>(mask.height())) {
                    continue;
                }
                for (std::size_t kernel_x = 0; kernel_x < kernel.width(); ++kernel_x) {
                    const std::ptrdiff_t image_x = static_cast<std::ptrdiff_t>(x) +
                                                   static_cast<std::ptrdiff_t>(kernel_x) - radius;
                    if (image_x < 0 || image_x >= static_cast<std::ptrdiff_t>(mask.width())) {
                        continue;
                    }
                    field += mask.at(static_cast<std::size_t>(image_x),
                                     static_cast<std::size_t>(image_y)) *
                             kernel.at(kernel_x, kernel_y);
                }
            }
            intensity.at(x, y) = field * field;
        }
    }
    return intensity;
}

}  // namespace miniopc
