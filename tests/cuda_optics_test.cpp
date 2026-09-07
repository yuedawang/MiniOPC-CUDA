#include "miniopc/layout.hpp"
#include "miniopc/optics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "CUDA optics test failed: " << message << '\n';
    }
    return condition;
}

}  // namespace

int run_test() {
    if (!miniopc::cuda_device_available()) {
        std::cout << "CUDA optics test skipped: no CUDA device is available.\n";
        return 77;
    }

    // Radius 4 gives required extents 41 x 39, selected as 42 x 40. This makes
    // the numerical comparison exercise extra zero padding in both dimensions.
    constexpr std::size_t width = 33;
    constexpr std::size_t height = 31;
    const miniopc::GaussianOpticsConfig config{1.75F, 4};
    miniopc::Image mask =
        miniopc::make_rectangular_mask(width, height, 10, 12, 12, 8);
    // The asymmetric edge pixels make an incorrect circular convolution visible.
    mask.at(0, 1) = 1.0F;
    mask.at(width - 2, height - 1) = 1.0F;

    const miniopc::Image cpu = miniopc::simulate_optics_cpu(mask, config);
    const miniopc::Image cuda_first = miniopc::simulate_optics_cuda(mask, config);
    const miniopc::Image cuda_second = miniopc::simulate_optics_cuda(mask, config);

    bool passed = true;
    passed &= check(cuda_first.width() == mask.width() &&
                        cuda_first.height() == mask.height(),
                    "output dimensions do not match the mask");

    float maximum_absolute_error = 0.0F;
    double absolute_error_sum = 0.0;
    float maximum_repeat_error = 0.0F;
    bool all_finite_and_non_negative = true;
    for (std::size_t index = 0; index < cpu.data().size(); ++index) {
        const float cuda_value = cuda_first.data()[index];
        const float absolute_error = std::abs(cpu.data()[index] - cuda_value);
        maximum_absolute_error = std::max(maximum_absolute_error, absolute_error);
        absolute_error_sum += static_cast<double>(absolute_error);
        maximum_repeat_error = std::max(
            maximum_repeat_error,
            std::abs(cuda_value - cuda_second.data()[index]));
        all_finite_and_non_negative &= std::isfinite(cuda_value) && cuda_value >= 0.0F;
    }
    const double mean_absolute_error =
        absolute_error_sum / static_cast<double>(cpu.data().size());

    // These tolerances allow normal single-precision FFT roundoff while remaining
    // tight enough to catch padding, kernel placement, normalization, or crop errors.
    constexpr float maximum_absolute_error_tolerance = 1.0e-4F;
    constexpr double mean_absolute_error_tolerance = 1.0e-5;
    constexpr float repeat_error_tolerance = 1.0e-6F;

    std::cout << "CPU/CUDA maximum absolute error: " << maximum_absolute_error << '\n'
              << "CPU/CUDA mean absolute error: " << mean_absolute_error << '\n'
              << "CUDA repeat maximum absolute error: " << maximum_repeat_error << '\n';

    passed &= check(all_finite_and_non_negative,
                    "output contains a negative or non-finite value");
    passed &= check(maximum_absolute_error <= maximum_absolute_error_tolerance,
                    "maximum absolute error exceeds 1e-4");
    passed &= check(mean_absolute_error <= mean_absolute_error_tolerance,
                    "mean absolute error exceeds 1e-5");
    passed &= check(maximum_repeat_error <= repeat_error_tolerance,
                    "repeated execution is not deterministic within 1e-6");

    if (passed) {
        std::cout << "MiniOPC-CUDA optical validation passed.\n";
        return 0;
    }
    return 1;
}

int main() {
    try {
        return run_test();
    } catch (const std::exception& error) {
        std::cerr << "CUDA optics test failed with an exception: "
                  << error.what() << '\n';
        return 1;
    }
}
