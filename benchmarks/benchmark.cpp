#include "miniopc/detail/fft_size.hpp"
#include "miniopc/image.hpp"
#include "miniopc/optics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kDefaultIterations = 5;
constexpr std::size_t kCudaWarmups = 2;

struct Options {
    std::filesystem::path output = "results/benchmark/benchmark.csv";
    std::vector<std::size_t> sizes{128, 256, 512, 1024};
    std::size_t iterations = kDefaultIterations;
    bool help = false;
};

struct Result {
    std::size_t size = 0;
    std::size_t required_width = 0;
    std::size_t required_height = 0;
    std::size_t fft_width = 0;
    std::size_t fft_height = 0;
    double cpu_median_ms = 0.0;
    double cpu_mean_ms = 0.0;
    bool has_cuda = false;
    double cuda_median_ms = 0.0;
    double cuda_mean_ms = 0.0;
};

std::size_t parse_positive(const std::string& option, const std::string& text) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    std::size_t used = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    if (used != text.size() || value == 0 ||
        value > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Invalid value for " + option + ": " + text);
    }
    return static_cast<std::size_t>(value);
}

std::vector<std::size_t> parse_sizes(const std::string& text) {
    std::vector<std::size_t> sizes;
    std::istringstream input(text);
    std::string token;
    while (std::getline(input, token, ',')) {
        sizes.push_back(parse_positive("--sizes", token));
    }
    if (sizes.empty() || (!text.empty() && text.back() == ',')) {
        throw std::invalid_argument(
            "--sizes must be a comma-separated list of positive integers");
    }
    return sizes;
}

Options parse_arguments(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--help" || option == "-h") {
            options.help = true;
            continue;
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("Missing value for command-line option: " + option);
        }
        const std::string value = argv[++index];
        if (option == "--output") {
            if (value.empty()) {
                throw std::invalid_argument("Output path must not be empty");
            }
            options.output = value;
        } else if (option == "--sizes") {
            options.sizes = parse_sizes(value);
        } else if (option == "--iterations") {
            options.iterations = parse_positive(option, value);
        } else {
            throw std::invalid_argument("Unknown command-line option: " + option);
        }
    }
    return options;
}

void print_usage() {
    std::cout
        << "Usage: miniopc_benchmark [options]\n"
        << "  --output <csv-file>   Output CSV path\n"
        << "  --sizes <n,n,...>     Square sizes (default: 128,256,512,1024)\n"
        << "  --iterations <count>  Measured repetitions per size (default: 5)\n"
        << "  --help                Show this help message\n";
}

miniopc::Image make_mask(std::size_t size) {
    miniopc::Image mask(size, size);
    const std::size_t line_width = std::max<std::size_t>(1, size / 32);
    const std::size_t space_width = std::max<std::size_t>(1, size / 24);
    const std::size_t period = line_width + space_width;
    const std::size_t line_region_end = size - size / 3;
    const std::size_t bar_begin_y = size - size / 4;
    const std::size_t bar_end_y = std::min(size, bar_begin_y + line_width);

    for (std::size_t y = 0; y < size; ++y) {
        for (std::size_t x = 0; x < size; ++x) {
            const bool line_space = y < line_region_end && x % period < line_width;
            const bool horizontal_bar = y >= bar_begin_y && y < bar_end_y &&
                                        x >= size / 8 && x < size - size / 8;
            const bool center_feature = x >= size / 3 && x < size / 2 &&
                                        y >= size / 3 && y < size / 2;
            if (line_space || horizontal_bar || center_feature) {
                mask.at(x, y) = 1.0F;
            }
        }
    }
    return mask;
}

void validate_cuda(const miniopc::Image& cpu,
                   const miniopc::Image& cuda,
                   std::size_t size) {
    if (cpu.width() != cuda.width() || cpu.height() != cuda.height()) {
        throw std::runtime_error("CPU/CUDA dimensions differ for size " +
                                 std::to_string(size));
    }
    float maximum_error = 0.0F;
    double error_sum = 0.0;
    for (std::size_t index = 0; index < cpu.data().size(); ++index) {
        const float cuda_value = cuda.data()[index];
        if (!std::isfinite(cuda_value) || cuda_value < 0.0F) {
            throw std::runtime_error("Invalid CUDA output for size " +
                                     std::to_string(size));
        }
        const float error = std::abs(cpu.data()[index] - cuda_value);
        maximum_error = std::max(maximum_error, error);
        error_sum += static_cast<double>(error);
    }
    const double mean_error = error_sum / static_cast<double>(cpu.data().size());
    std::cout << "  correctness: max abs error=" << maximum_error
              << ", mean abs error=" << mean_error << '\n';
    if (maximum_error > 1.0e-4F || mean_error > 1.0e-5) {
        throw std::runtime_error(
            "CPU/CUDA numerical agreement failed for size " + std::to_string(size));
    }
}

template <typename Simulation>
double measure_ms(Simulation simulation, double* checksum) {
    const auto start = std::chrono::steady_clock::now();
    const miniopc::Image result = simulation();
    const auto end = std::chrono::steady_clock::now();
    // Consume a value outside the interval so post-processing is not timed.
    *checksum += result.data()[result.data().size() / 2];
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 0
               ? (values[middle - 1] + values[middle]) / 2.0
               : values[middle];
}

double mean(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

void write_results(const std::filesystem::path& path,
                   const std::vector<Result>& results) {
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to open benchmark CSV: " + path.string());
    }
    output << "size,cpu_ms,cuda_ms,speedup,cpu_mean_ms,cuda_mean_ms,"
              "required_width,required_height,fft_width,fft_height\n"
           << std::setprecision(10);
    for (const Result& result : results) {
        output << result.size << ',' << result.cpu_median_ms << ',';
        if (result.has_cuda) {
            output << result.cuda_median_ms << ','
                   << result.cpu_median_ms / result.cuda_median_ms << ','
                   << result.cpu_mean_ms << ',' << result.cuda_mean_ms;
        } else {
            output << "NA,NA," << result.cpu_mean_ms << ",NA";
        }
        output << ',' << result.required_width << ',' << result.required_height
               << ',' << result.fft_width << ',' << result.fft_height << '\n';
    }
    if (!output) {
        throw std::runtime_error("Unable to write benchmark CSV: " + path.string());
    }
}

int run_benchmark(const Options& options) {
    const miniopc::GaussianOpticsConfig config{2.0F, 6};
    const miniopc::Image kernel = miniopc::make_gaussian_kernel(config);
    bool cuda_available = false;
#ifdef MINIOPC_ENABLE_CUDA
    cuda_available = miniopc::cuda_device_available();
    if (!cuda_available) {
        std::cout << "CUDA is enabled, but no device is available; "
                     "CUDA CSV fields will be NA.\n";
    }
#else
    std::cout << "Built without CUDA support; CUDA CSV fields will be NA.\n";
#endif

    std::cout << "MiniOPC-CUDA optical benchmark\n"
              << "Gaussian sigma: " << config.sigma << '\n'
              << "Kernel radius: " << config.kernel_radius << '\n'
              << "Measured repetitions: " << options.iterations << '\n'
              << "CUDA warm-up calls per size: "
              << (cuda_available ? kCudaWarmups : 0) << '\n';

    std::vector<Result> results;
    double checksum = 0.0;
    for (std::size_t size : options.sizes) {
        const std::size_t required_width =
            miniopc::detail::checked_linear_convolution_extent(size, kernel.width());
        const std::size_t required_height =
            miniopc::detail::checked_linear_convolution_extent(size, kernel.height());
        const std::size_t fft_width =
            miniopc::detail::next_fft_friendly_size(required_width);
        const std::size_t fft_height =
            miniopc::detail::next_fft_friendly_size(required_height);
        std::cout << "Size " << size << " x " << size
                  << ", required convolution " << required_width << " x "
                  << required_height << ", FFT " << fft_width << " x "
                  << fft_height << '\n';
        const miniopc::Image mask = make_mask(size);

        // The untimed CPU result is the correctness reference and a CPU warm-up.
        const miniopc::Image cpu_reference =
            miniopc::simulate_optics_cpu(mask, config);
#ifdef MINIOPC_ENABLE_CUDA
        if (cuda_available) {
            const miniopc::Image cuda_reference =
                miniopc::simulate_optics_cuda(mask, config);
            validate_cuda(cpu_reference, cuda_reference, size);
            for (std::size_t warmup = 0; warmup < kCudaWarmups; ++warmup) {
                const miniopc::Image warmup_result =
                    miniopc::simulate_optics_cuda(mask, config);
                checksum += warmup_result.data()[warmup_result.data().size() / 2];
            }
        }
#endif

        std::vector<double> cpu_samples;
        for (std::size_t iteration = 0; iteration < options.iterations; ++iteration) {
            cpu_samples.push_back(measure_ms(
                [&]() { return miniopc::simulate_optics_cpu(mask, config); },
                &checksum));
        }

        Result result;
        result.size = size;
        result.required_width = required_width;
        result.required_height = required_height;
        result.fft_width = fft_width;
        result.fft_height = fft_height;
        result.cpu_median_ms = median(cpu_samples);
        result.cpu_mean_ms = mean(cpu_samples);
#ifdef MINIOPC_ENABLE_CUDA
        if (cuda_available) {
            std::vector<double> cuda_samples;
            for (std::size_t iteration = 0; iteration < options.iterations; ++iteration) {
                cuda_samples.push_back(measure_ms(
                    [&]() { return miniopc::simulate_optics_cuda(mask, config); },
                    &checksum));
            }
            result.has_cuda = true;
            result.cuda_median_ms = median(cuda_samples);
            result.cuda_mean_ms = mean(cuda_samples);
        }
#endif
        std::cout << "  CPU median: " << result.cpu_median_ms << " ms\n";
        if (result.has_cuda) {
            std::cout << "  CUDA end-to-end median: " << result.cuda_median_ms
                      << " ms\n"
                      << "  Speedup: "
                      << result.cpu_median_ms / result.cuda_median_ms << "x\n";
        }
        results.push_back(result);
    }

    if (!std::isfinite(checksum)) {
        throw std::runtime_error("Benchmark produced a non-finite checksum");
    }
    write_results(options.output, results);
    std::cout << "Benchmark CSV: " << options.output.string() << '\n';
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_arguments(argc, argv);
        if (options.help) {
            print_usage();
            return 0;
        }
        return run_benchmark(options);
    } catch (const std::exception& error) {
        std::cerr << "miniopc_benchmark error: " << error.what() << '\n';
        return 1;
    }
}
