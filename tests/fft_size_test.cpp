#include "miniopc/detail/fft_size.hpp"

#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FFT size test failed: " << message << '\n';
    }
    return condition;
}

bool has_only_allowed_factors(std::size_t value) {
    if (value == 0) {
        return false;
    }
    for (const std::size_t factor : {2U, 3U, 5U, 7U}) {
        while (value % factor == 0) {
            value /= factor;
        }
    }
    return value == 1;
}

}  // namespace

int main() {
    bool passed = true;

    passed &= check(miniopc::detail::checked_linear_convolution_extent(128, 13) ==
                        140,
                    "the required linear-convolution extent is incorrect");

    for (const std::size_t friendly : {1U, 2U, 3U, 5U, 7U, 8U, 140U}) {
        passed &= check(miniopc::detail::next_fft_friendly_size(friendly) == friendly,
                        "an FFT-friendly size changed");
    }

    struct Mapping {
        std::size_t required;
        std::size_t selected;
    };
    constexpr Mapping mappings[] = {
        {11, 12}, {268, 270}, {524, 525}, {1036, 1050}, {2060, 2100}};
    for (const Mapping mapping : mappings) {
        const std::size_t selected =
            miniopc::detail::next_fft_friendly_size(mapping.required);
        passed &= check(selected == mapping.selected,
                        "a non-friendly size did not round to the expected value");
        passed &= check(selected >= mapping.required,
                        "a selected size is smaller than the required extent");
        passed &= check(has_only_allowed_factors(selected),
                        "a selected size contains a disallowed prime factor");
    }

    for (std::size_t required = 1; required <= 4096; ++required) {
        const std::size_t selected =
            miniopc::detail::next_fft_friendly_size(required);
        passed &= check(selected >= required,
                        "a selected size is smaller than the required extent");
        passed &= check(has_only_allowed_factors(selected),
                        "a selected size contains a disallowed prime factor");
    }

    bool zero_rejected = false;
    try {
        static_cast<void>(miniopc::detail::next_fft_friendly_size(0));
    } catch (const std::invalid_argument&) {
        zero_rejected = true;
    }
    passed &= check(zero_rejected, "zero was accepted as an FFT extent");

    bool overflow_rejected = false;
    try {
        static_cast<void>(miniopc::detail::checked_linear_convolution_extent(
            std::numeric_limits<std::size_t>::max(), 2));
    } catch (const std::invalid_argument&) {
        overflow_rejected = true;
    }
    passed &= check(overflow_rejected,
                    "linear-convolution extent overflow was not rejected");

    if (passed) {
        std::cout << "MiniOPC-CUDA FFT size test passed.\n";
        return 0;
    }
    return 1;
}
