#include "miniopc/io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace miniopc {

namespace {

void validate_image_for_export(const Image& image) {
    if (image.width() == 0 || image.height() == 0) {
        throw std::invalid_argument("Cannot export an empty image");
    }
}

}  // namespace

void write_pgm(const Image& image, const std::filesystem::path& output_path) {
    validate_image_for_export(image);
    const auto minimum_and_maximum = std::minmax_element(image.data().begin(), image.data().end());
    float minimum_value = *minimum_and_maximum.first;
    float maximum_value = *minimum_and_maximum.second;

    if (!std::isfinite(minimum_value) || !std::isfinite(maximum_value)) {
        throw std::invalid_argument("Cannot export an image containing non-finite values");
    }
    if (minimum_value == maximum_value) {
        minimum_value = minimum_value > 0.0F ? 0.0F : minimum_value;
        maximum_value = maximum_value > minimum_value ? maximum_value : minimum_value + 1.0F;
    }

    write_pgm(image, output_path, minimum_value, maximum_value);
}

void write_pgm(const Image& image,
               const std::filesystem::path& output_path,
               float minimum_value,
               float maximum_value) {
    validate_image_for_export(image);
    if (!std::isfinite(minimum_value) || !std::isfinite(maximum_value) ||
        maximum_value <= minimum_value) {
        throw std::invalid_argument("PGM output range must be finite and increasing");
    }

    std::ofstream output(output_path);
    if (!output) {
        throw std::runtime_error("Unable to open PGM output file: " + output_path.string());
    }

    output << "P2\n" << image.width() << ' ' << image.height() << "\n255\n";
    const float scale = 255.0F / (maximum_value - minimum_value);
    for (std::size_t y = 0; y < image.height(); ++y) {
        for (std::size_t x = 0; x < image.width(); ++x) {
            const float value = image.at(x, y);
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Cannot export an image containing non-finite values");
            }
            const float scaled = (value - minimum_value) * scale;
            const int pixel = static_cast<int>(std::lround(std::clamp(scaled, 0.0F, 255.0F)));
            output << pixel << (x + 1 == image.width() ? '\n' : ' ');
        }
    }

    if (!output) {
        throw std::runtime_error("Unable to write PGM output file: " + output_path.string());
    }
}

}  // namespace miniopc
