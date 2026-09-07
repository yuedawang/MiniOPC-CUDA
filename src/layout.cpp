#include "miniopc/layout.hpp"

#include <limits>
#include <stdexcept>

namespace miniopc {

namespace {

void validate_image_size(std::size_t width, std::size_t height) {
    if (width == 0 || height == 0) {
        throw std::invalid_argument("Image dimensions must be greater than zero");
    }
}

}  // namespace

Image make_rectangular_mask(std::size_t image_width,
                            std::size_t image_height,
                            std::size_t rectangle_x,
                            std::size_t rectangle_y,
                            std::size_t rectangle_width,
                            std::size_t rectangle_height) {
    validate_image_size(image_width, image_height);
    if (rectangle_width == 0 || rectangle_height == 0) {
        throw std::invalid_argument("Rectangle dimensions must be greater than zero");
    }
    if (rectangle_x >= image_width || rectangle_y >= image_height ||
        rectangle_width > image_width - rectangle_x ||
        rectangle_height > image_height - rectangle_y) {
        throw std::invalid_argument("Rectangle must fit inside the image");
    }

    Image mask(image_width, image_height);
    const std::size_t end_x = rectangle_x + rectangle_width;
    const std::size_t end_y = rectangle_y + rectangle_height;

    for (std::size_t y = rectangle_y; y < end_y; ++y) {
        for (std::size_t x = rectangle_x; x < end_x; ++x) {
            mask.at(x, y) = 1.0F;
        }
    }
    return mask;
}

Image make_line_space_mask(std::size_t image_width,
                           std::size_t image_height,
                           std::size_t line_width,
                           std::size_t space_width) {
    validate_image_size(image_width, image_height);
    if (line_width == 0 || space_width == 0) {
        throw std::invalid_argument("Line and space widths must be greater than zero");
    }
    if (line_width > std::numeric_limits<std::size_t>::max() - space_width) {
        throw std::invalid_argument("Line-space period is too large");
    }

    const std::size_t period = line_width + space_width;
    Image mask(image_width, image_height);
    for (std::size_t y = 0; y < image_height; ++y) {
        for (std::size_t x = 0; x < image_width; ++x) {
            if (x % period < line_width) {
                mask.at(x, y) = 1.0F;
            }
        }
    }
    return mask;
}

}  // namespace miniopc
