#pragma once

#include <cstddef>
#include <vector>

namespace miniopc {

class Image {
public:
    Image() = default;
    Image(std::size_t width, std::size_t height);
    Image(std::size_t width, std::size_t height, float initial_value);

    std::size_t width() const noexcept;
    std::size_t height() const noexcept;

    float& at(std::size_t x, std::size_t y);
    const float& at(std::size_t x, std::size_t y) const;

    std::vector<float>& data() noexcept;
    const std::vector<float>& data() const noexcept;

private:
    std::size_t width_ = 0;
    std::size_t height_ = 0;
    std::vector<float> data_;
};

}  // namespace miniopc