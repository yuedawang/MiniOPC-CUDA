#include "miniopc/image.hpp"

#include <stdexcept>

namespace miniopc {

Image::Image(std::size_t width, std::size_t height)
    : Image(width, height, 0.0F) {}

Image::Image(std::size_t width, std::size_t height, float initial_value)
    : width_(width), height_(height), data_(width * height, initial_value) {}

std::size_t Image::width() const noexcept {
    return width_;
}

std::size_t Image::height() const noexcept {
    return height_;
}

float& Image::at(std::size_t x, std::size_t y) {
    if (x >= width_ || y >= height_) {
        throw std::out_of_range("Image coordinates are outside the image bounds");
    }
    return data_[y * width_ + x];
}

const float& Image::at(std::size_t x, std::size_t y) const {
    if (x >= width_ || y >= height_) {
        throw std::out_of_range("Image coordinates are outside the image bounds");
    }
    return data_[y * width_ + x];
}

std::vector<float>& Image::data() noexcept {
    return data_;
}

const std::vector<float>& Image::data() const noexcept {
    return data_;
}

}  // namespace miniopc