#pragma once

#include "miniopc/image.hpp"

#include <cstddef>

namespace miniopc {

Image make_rectangular_mask(std::size_t image_width,
                            std::size_t image_height,
                            std::size_t rectangle_x,
                            std::size_t rectangle_y,
                            std::size_t rectangle_width,
                            std::size_t rectangle_height);

Image make_line_space_mask(std::size_t image_width,
                           std::size_t image_height,
                           std::size_t line_width,
                           std::size_t space_width);

}  // namespace miniopc
