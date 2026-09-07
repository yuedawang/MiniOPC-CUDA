#pragma once

#include "miniopc/image.hpp"

#include <filesystem>

namespace miniopc {

void write_pgm(const Image& image, const std::filesystem::path& output_path);
void write_pgm(const Image& image,
               const std::filesystem::path& output_path,
               float minimum_value,
               float maximum_value);

}  // namespace miniopc
