#include "miniopc/opc.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "CUDA OPC test failed: " << message << '\n';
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

}  // namespace

int run_test() {
    if (!miniopc::cuda_device_available()) {
        std::cout << "CUDA OPC test skipped: no CUDA device is available.\n";
        return 77;
    }

    const miniopc::Image target = make_opc_target();
    const miniopc::GaussianOpticsConfig optics_config{2.0F, 6};
    const miniopc::OpcConfig opc_config{12, 0.25F, 1, 0.0F};
    const miniopc::OpcResult cpu =
        miniopc::run_opc(target, optics_config, 0.25F, opc_config,
                         miniopc::OpticalBackend::Cpu);
    const miniopc::OpcResult cuda =
        miniopc::run_opc(target, optics_config, 0.25F, opc_config,
                         miniopc::OpticalBackend::Cuda);

    std::cout << "CPU initial mismatch: " << cpu.initial_mismatch_rate << '\n'
              << "CPU final mismatch: " << cpu.final_mismatch_rate << '\n'
              << "CUDA initial mismatch: " << cuda.initial_mismatch_rate << '\n'
              << "CUDA final mismatch: " << cuda.final_mismatch_rate << '\n';

    bool passed = true;
    constexpr float mismatch_tolerance = 0.01F;
    passed &= check(cpu.final_mismatch_rate < cpu.initial_mismatch_rate,
                    "CPU reference did not improve");
    passed &= check(cuda.final_mismatch_rate < cuda.initial_mismatch_rate,
                    "CUDA OPC did not improve");
    passed &= check(std::abs(cpu.initial_mismatch_rate - cuda.initial_mismatch_rate) <=
                        mismatch_tolerance,
                    "CPU and CUDA initial mismatch rates differ by more than 0.01");
    passed &= check(std::abs(cpu.final_mismatch_rate - cuda.final_mismatch_rate) <=
                        mismatch_tolerance,
                    "CPU and CUDA final mismatch rates differ by more than 0.01");

    if (passed) {
        std::cout << "MiniOPC-CUDA CPU/CUDA OPC consistency test passed.\n";
        return 0;
    }
    return 1;
}

int main() {
    try {
        return run_test();
    } catch (const std::exception& error) {
        std::cerr << "CUDA OPC test failed with an exception: "
                  << error.what() << '\n';
        return 1;
    }
}
