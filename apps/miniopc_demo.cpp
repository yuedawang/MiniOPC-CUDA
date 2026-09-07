#include "miniopc/io.hpp"
#include "miniopc/metrics.hpp"
#include "miniopc/opc.hpp"
#include "miniopc/optics.hpp"
#include "miniopc/resist.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

struct DemoOptions {
    std::filesystem::path output_directory = "output";
    std::string backend = "cpu";
    float sigma = 2.0F;
    std::size_t kernel_radius = 6;
    float resist_threshold = 0.25F;
    bool run_opc = false;
    std::size_t opc_iterations = 12;
    float opc_learning_rate = 0.25F;
};

float parse_float(const std::string& option, const std::string& text) {
    std::size_t parsed_characters = 0;
    float value = 0.0F;
    try {
        value = std::stof(text, &parsed_characters);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    if (parsed_characters != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    return value;
}

std::size_t parse_size(const std::string& option,
                       const std::string& text,
                       bool allow_zero) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }

    std::size_t parsed_characters = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &parsed_characters);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    if (parsed_characters != text.size() || (!allow_zero && value == 0) ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    return static_cast<std::size_t>(value);
}

DemoOptions parse_arguments(int argc, char* argv[]) {
    DemoOptions options;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--opc") {
            options.run_opc = true;
            continue;
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("Missing value for command-line option: " + option);
        }
        const std::string value = argv[++index];

        if (option == "--output") {
            if (value.empty()) {
                throw std::invalid_argument("Output directory must not be empty");
            }
            options.output_directory = value;
        } else if (option == "--backend") {
            if (value != "cpu" && value != "cuda") {
                throw std::invalid_argument("Backend must be either cpu or cuda");
            }
            options.backend = value;
        } else if (option == "--sigma") {
            options.sigma = parse_float(option, value);
            if (options.sigma <= 0.0F) {
                throw std::invalid_argument("Gaussian sigma must be greater than zero");
            }
        } else if (option == "--kernel-radius") {
            options.kernel_radius = parse_size(option, value, false);
        } else if (option == "--threshold") {
            options.resist_threshold = parse_float(option, value);
            if (options.resist_threshold < 0.0F || options.resist_threshold > 1.0F) {
                throw std::invalid_argument("Resist threshold must be between zero and one");
            }
        } else if (option == "--opc-iterations") {
            options.opc_iterations = parse_size(option, value, true);
        } else if (option == "--opc-learning-rate") {
            options.opc_learning_rate = parse_float(option, value);
            if (options.opc_learning_rate <= 0.0F) {
                throw std::invalid_argument("OPC learning rate must be greater than zero");
            }
        } else {
            throw std::invalid_argument("Unknown command-line option: " + option);
        }
    }
    return options;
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

miniopc::Image make_demo_target() {
    miniopc::Image target(128, 128);
    fill_rectangle(target, 32, 32, 16, 64);
    fill_rectangle(target, 32, 80, 52, 16);
    fill_rectangle(target, 88, 44, 14, 38);
    return target;
}

miniopc::OpticalBackend selected_backend(const DemoOptions& options) {
    return options.backend == "cpu" ? miniopc::OpticalBackend::Cpu
                                    : miniopc::OpticalBackend::Cuda;
}

miniopc::Image simulate_selected(const miniopc::Image& mask,
                                 const miniopc::GaussianOpticsConfig& config,
                                 const DemoOptions& options) {
    if (options.backend == "cpu") {
        return miniopc::simulate_optics_cpu(mask, config);
    }
#ifdef MINIOPC_ENABLE_CUDA
    if (!miniopc::cuda_device_available()) {
        throw std::runtime_error("CUDA backend requested, but no CUDA device is available");
    }
    return miniopc::simulate_optics_cuda(mask, config);
#else
    throw std::runtime_error(
        "CUDA backend requested, but this binary was built without CUDA support");
#endif
}

void prepare_output_directory(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error("Output path is not a directory: " + directory.string());
    }
}

void write_opc_history(const std::vector<float>& history,
                       const std::filesystem::path& output_path) {
    std::ofstream output(output_path);
    if (!output) {
        throw std::runtime_error("Unable to open OPC history file: " + output_path.string());
    }
    output << "iteration,mismatch_rate\n" << std::setprecision(9);
    for (std::size_t iteration = 0; iteration < history.size(); ++iteration) {
        output << iteration << ',' << history[iteration] << '\n';
    }
    if (!output) {
        throw std::runtime_error("Unable to write OPC history file: " + output_path.string());
    }
}

void run_lithography_demo(const miniopc::Image& target,
                          const miniopc::GaussianOpticsConfig& optics_config,
                          const DemoOptions& options) {
    const miniopc::Image aerial = simulate_selected(target, optics_config, options);
    const miniopc::Image printed =
        miniopc::apply_threshold_resist(aerial, options.resist_threshold);

    miniopc::write_pgm(target, options.output_directory / "target.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(aerial, options.output_directory / "aerial.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(printed, options.output_directory / "printed.pgm", 0.0F, 1.0F);

    std::cout << "MiniOPC-CUDA lithography demo\n"
              << "Optical backend: " << options.backend << '\n'
              << "Image size: " << target.width() << " x " << target.height() << '\n'
              << "Gaussian sigma: " << options.sigma << '\n'
              << "Kernel radius: " << options.kernel_radius << '\n'
              << "Resist threshold: " << options.resist_threshold << '\n'
              << std::setprecision(7)
              << "MSE: " << miniopc::mean_squared_error(target, printed) << '\n'
              << "MAE: " << miniopc::mean_absolute_error(target, printed) << '\n'
              << "Binary mismatch rate: "
              << miniopc::binary_mismatch_rate(target, printed) << '\n'
              << "Output directory: " << options.output_directory.string() << '\n';
}

void run_opc_demo(const miniopc::Image& target,
                  const miniopc::GaussianOpticsConfig& optics_config,
                  const DemoOptions& options) {
    const miniopc::Image initial_mask = target;
    const miniopc::Image before_aerial =
        simulate_selected(initial_mask, optics_config, options);
    const miniopc::Image before_printed =
        miniopc::apply_threshold_resist(before_aerial, options.resist_threshold);

    const miniopc::OpcConfig opc_config{
        options.opc_iterations, options.opc_learning_rate, 1, 0.0F};
    const miniopc::OpcResult result =
        miniopc::run_opc(target, initial_mask, optics_config, options.resist_threshold,
                         opc_config, selected_backend(options));
    const miniopc::Image after_aerial =
        simulate_selected(result.optimized_mask, optics_config, options);
    const miniopc::Image after_printed =
        miniopc::apply_threshold_resist(after_aerial, options.resist_threshold);

    miniopc::write_pgm(target, options.output_directory / "target.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(initial_mask, options.output_directory / "initial_mask.pgm",
                       0.0F, 1.0F);
    miniopc::write_pgm(before_aerial,
                       options.output_directory / "before_opc_aerial.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(before_printed,
                       options.output_directory / "before_opc_printed.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(result.optimized_mask,
                       options.output_directory / "optimized_mask.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(after_aerial,
                       options.output_directory / "after_opc_aerial.pgm", 0.0F, 1.0F);
    miniopc::write_pgm(after_printed,
                       options.output_directory / "after_opc_printed.pgm", 0.0F, 1.0F);
    write_opc_history(result.mismatch_history,
                      options.output_directory / "opc_history.csv");

    const float relative_reduction =
        result.initial_mismatch_rate > 0.0F
            ? 100.0F * (result.initial_mismatch_rate - result.final_mismatch_rate) /
                  result.initial_mismatch_rate
            : 0.0F;
    std::cout << "MiniOPC-CUDA OPC demo\n"
              << "Optical backend: " << options.backend << '\n'
              << "Image size: " << target.width() << " x " << target.height() << '\n'
              << "OPC iterations: " << result.iterations_executed << '\n'
              << "Learning rate: " << options.opc_learning_rate << '\n'
              << std::setprecision(7)
              << "Initial mismatch rate: " << result.initial_mismatch_rate << '\n'
              << "Final mismatch rate: " << result.final_mismatch_rate << '\n'
              << "Relative mismatch reduction: " << relative_reduction << "%\n"
              << "Output directory: " << options.output_directory.string() << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const DemoOptions options = parse_arguments(argc, argv);
        const miniopc::Image target = make_demo_target();
        const miniopc::GaussianOpticsConfig optics_config{
            options.sigma, options.kernel_radius};
        prepare_output_directory(options.output_directory);

        if (options.run_opc) {
            run_opc_demo(target, optics_config, options);
        } else {
            run_lithography_demo(target, optics_config, options);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "miniopc_demo error: " << error.what() << '\n';
        return 1;
    }
}
