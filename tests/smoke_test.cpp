#include "miniopc/image.hpp"
#include "miniopc/layout.hpp"
#include "miniopc/metrics.hpp"
#include "miniopc/optics.hpp"
#include "miniopc/resist.hpp"

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "Smoke test failed: " << message << '\n';
    }
    return condition;
}

bool approximately_equal(float left, float right, float tolerance = 1.0e-6F) {
    return std::abs(left - right) <= tolerance;
}

}  // namespace

int main() {
    bool passed = true;

    miniopc::Image image(3, 2, 0.25F);
    passed &= check(image.width() == 3 && image.height() == 2,
                    "unexpected image dimensions");
    passed &= check(image.at(2, 1) == 0.25F, "unexpected initial pixel value");

    bool bounds_check_worked = false;
    try {
        static_cast<void>(image.at(3, 0));
    } catch (const std::out_of_range&) {
        bounds_check_worked = true;
    }
    passed &= check(bounds_check_worked, "Image::at did not reject an invalid coordinate");

    const miniopc::Image rectangle = miniopc::make_rectangular_mask(8, 6, 2, 1, 3, 4);
    passed &= check(miniopc::count_active_pixels(rectangle) == 12,
                    "rectangle has the wrong area");
    passed &= check(rectangle.at(2, 1) == 1.0F && rectangle.at(4, 4) == 1.0F,
                    "expected rectangle pixels are not active");
    passed &= check(rectangle.at(1, 1) == 0.0F && rectangle.at(5, 4) == 0.0F,
                    "pixels outside the rectangle are not zero");

    const miniopc::Image lines = miniopc::make_line_space_mask(7, 2, 2, 1);
    passed &= check(lines.at(0, 0) == 1.0F && lines.at(1, 1) == 1.0F &&
                        lines.at(2, 0) == 0.0F && lines.at(3, 1) == 1.0F,
                    "line-space pattern is incorrect");

    const miniopc::GaussianOpticsConfig optics_config{1.0F, 2};
    const miniopc::Image kernel = miniopc::make_gaussian_kernel(optics_config);
    const float kernel_sum = std::accumulate(kernel.data().begin(), kernel.data().end(), 0.0F);
    passed &= check(kernel.width() == 5 && kernel.height() == 5,
                    "Gaussian kernel has incorrect dimensions");
    passed &= check(approximately_equal(kernel_sum, 1.0F, 1.0e-5F),
                    "Gaussian kernel is not normalized");

    const miniopc::Image optical_mask = miniopc::make_rectangular_mask(7, 7, 3, 3, 1, 1);
    const miniopc::Image intensity =
        miniopc::simulate_optics_cpu(optical_mask, optics_config);
    passed &= check(intensity.width() == optical_mask.width() &&
                        intensity.height() == optical_mask.height(),
                    "optical output dimensions do not match the mask");
    bool all_non_negative = true;
    bool any_non_zero = false;
    for (float value : intensity.data()) {
        all_non_negative &= value >= 0.0F;
        any_non_zero |= value > 0.0F;
    }
    passed &= check(all_non_negative, "optical intensity contains a negative value");
    passed &= check(any_non_zero, "non-empty mask produced an empty optical image");

    miniopc::Image resist_input(2, 2);
    resist_input.at(0, 0) = 0.49F;
    resist_input.at(1, 0) = 0.50F;
    resist_input.at(0, 1) = 0.75F;
    const miniopc::Image resist = miniopc::apply_threshold_resist(resist_input, 0.50F);
    passed &= check(resist.at(0, 0) == 0.0F && resist.at(1, 0) == 1.0F &&
                        resist.at(0, 1) == 1.0F && resist.at(1, 1) == 0.0F,
                    "threshold resist behavior is incorrect");

    miniopc::Image reference(2, 2);
    miniopc::Image candidate(2, 2);
    passed &= check(miniopc::mean_squared_error(reference, candidate) == 0.0F,
                    "identical images have non-zero MSE");
    passed &= check(miniopc::mean_absolute_error(reference, candidate) == 0.0F,
                    "identical images have non-zero MAE");
    passed &= check(miniopc::binary_mismatch_rate(reference, candidate) == 0.0F,
                    "identical binary images have non-zero mismatch rate");

    candidate.at(1, 1) = 1.0F;
    passed &= check(approximately_equal(miniopc::mean_squared_error(reference, candidate), 0.25F),
                    "single-pixel MSE is incorrect");
    passed &= check(approximately_equal(miniopc::mean_absolute_error(reference, candidate), 0.25F),
                    "single-pixel MAE is incorrect");
    passed &= check(approximately_equal(
                        miniopc::binary_mismatch_rate(reference, candidate), 0.25F),
                    "single-pixel binary mismatch rate is incorrect");

    bool dimension_check_worked = false;
    try {
        static_cast<void>(miniopc::mean_absolute_error(reference, miniopc::Image(3, 2)));
    } catch (const std::invalid_argument&) {
        dimension_check_worked = true;
    }
    passed &= check(dimension_check_worked, "metrics accepted images with different dimensions");

    if (passed) {
        std::cout << "MiniOPC-CUDA smoke test passed.\n";
        return 0;
    }
    return 1;
}
