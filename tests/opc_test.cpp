#include "miniopc/opc.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "OPC test failed: " << message << '\n';
    }
    return condition;
}

void fill_rectangle(miniopc::Image& image,
                    std::size_t x,
                    std::size_t y,
                    std::size_t width,
                    std::size_t height) {
    for (std::size_t row = y; row < y + height; ++row) {
        for (std::size_t column = x; column < x + width; ++column) {
            image.at(column, row) = 1.0F;
        }
    }
}

miniopc::Image make_opc_target() {
    miniopc::Image target(64, 64);
    fill_rectangle(target, 14, 12, 10, 36);
    fill_rectangle(target, 14, 38, 28, 10);
    fill_rectangle(target, 45, 20, 8, 20);
    return target;
}

bool images_equal(const miniopc::Image& left, const miniopc::Image& right) {
    return left.width() == right.width() && left.height() == right.height() &&
           left.data() == right.data();
}

}  // namespace

int main() {
    bool passed = true;
    const miniopc::Image target = make_opc_target();
    const miniopc::GaussianOpticsConfig optics_config{2.0F, 6};
    const miniopc::OpcConfig opc_config{12, 0.25F, 1, 0.0F};

    const miniopc::OpcResult first =
        miniopc::run_opc(target, optics_config, 0.25F, opc_config);
    const miniopc::OpcResult second =
        miniopc::run_opc(target, optics_config, 0.25F, opc_config);

    passed &= check(first.optimized_mask.width() == target.width() &&
                        first.optimized_mask.height() == target.height(),
                    "optimized mask dimensions do not match the target");
    passed &= check(first.mismatch_history.size() == first.iterations_executed + 1,
                    "history length does not match the executed iteration count");

    bool mask_is_bounded = true;
    bool mask_changed = false;
    for (std::size_t index = 0; index < first.optimized_mask.data().size(); ++index) {
        const float value = first.optimized_mask.data()[index];
        mask_is_bounded &= std::isfinite(value) && value >= 0.0F && value <= 1.0F;
        mask_changed |= value != target.data()[index];
    }
    passed &= check(mask_is_bounded, "optimized mask contains a value outside [0, 1]");
    passed &= check(mask_changed, "OPC did not change the initial mask");

    bool finite_history = true;
    for (float mismatch : first.mismatch_history) {
        finite_history &= std::isfinite(mismatch) && mismatch >= 0.0F && mismatch <= 1.0F;
    }
    passed &= check(finite_history, "mismatch history contains an invalid value");
    passed &= check(first.final_mismatch_rate < first.initial_mismatch_rate,
                    "default OPC case did not improve binary mismatch");
    passed &= check(first.initial_mismatch_rate == first.mismatch_history.front() &&
                        first.final_mismatch_rate == first.mismatch_history.back(),
                    "summary mismatch values disagree with the history");
    passed &= check(images_equal(first.optimized_mask, second.optimized_mask) &&
                        first.mismatch_history == second.mismatch_history,
                    "repeated CPU OPC runs are not deterministic");

    const miniopc::OpcConfig zero_iteration_config{0, 0.25F, 1, 0.0F};
    const miniopc::OpcResult zero_iteration =
        miniopc::run_opc(target, optics_config, 0.25F, zero_iteration_config);
    passed &= check(zero_iteration.iterations_executed == 0 &&
                        zero_iteration.mismatch_history.size() == 1,
                    "zero OPC iterations were not handled as a no-op");
    passed &= check(images_equal(zero_iteration.optimized_mask, target),
                    "zero OPC iterations changed the mask");

    bool invalid_learning_rate_rejected = false;
    try {
        static_cast<void>(miniopc::run_opc(
            target, optics_config, 0.25F, miniopc::OpcConfig{4, 0.0F, 1, 0.0F}));
    } catch (const std::invalid_argument&) {
        invalid_learning_rate_rejected = true;
    }
    passed &= check(invalid_learning_rate_rejected,
                    "OPC accepted a zero learning rate");

    bool invalid_dimensions_rejected = false;
    try {
        static_cast<void>(miniopc::run_opc(
            target, miniopc::Image(8, 8), optics_config, 0.25F, opc_config));
    } catch (const std::invalid_argument&) {
        invalid_dimensions_rejected = true;
    }
    passed &= check(invalid_dimensions_rejected,
                    "OPC accepted mismatched target and mask dimensions");

    std::cout << "CPU initial mismatch: " << first.initial_mismatch_rate << '\n'
              << "CPU final mismatch: " << first.final_mismatch_rate << '\n'
              << "CPU OPC iterations: " << first.iterations_executed << '\n';

    if (passed) {
        std::cout << "MiniOPC-CUDA OPC test passed.\n";
        return 0;
    }
    return 1;
}
