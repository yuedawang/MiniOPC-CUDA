#include "miniopc/opc.hpp"

#include "miniopc/metrics.hpp"
#include "miniopc/resist.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace miniopc {

namespace {

void validate_inputs(const Image& target,
                     const Image& initial_mask,
                     float resist_threshold,
                     const OpcConfig& config) {
    if (target.width() == 0 || target.height() == 0) {
        throw std::invalid_argument("OPC target must not be empty");
    }
    if (target.width() != initial_mask.width() || target.height() != initial_mask.height()) {
        throw std::invalid_argument("OPC target and initial mask must have matching dimensions");
    }
    for (float value : target.data()) {
        if (!std::isfinite(value) || (value != 0.0F && value != 1.0F)) {
            throw std::invalid_argument("OPC target must contain only binary values");
        }
    }
    for (float value : initial_mask.data()) {
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
            throw std::invalid_argument("OPC initial mask values must be finite and in [0, 1]");
        }
    }
    if (!std::isfinite(resist_threshold) || resist_threshold < 0.0F ||
        resist_threshold > 1.0F) {
        throw std::invalid_argument("OPC resist threshold must be finite and in [0, 1]");
    }
    if (!std::isfinite(config.learning_rate) || config.learning_rate <= 0.0F) {
        throw std::invalid_argument("OPC learning rate must be finite and greater than zero");
    }
    if (!std::isfinite(config.convergence_tolerance) ||
        config.convergence_tolerance < 0.0F || config.convergence_tolerance > 1.0F) {
        throw std::invalid_argument("OPC convergence tolerance must be finite and in [0, 1]");
    }
}

Image simulate_optics(const Image& mask,
                      const GaussianOpticsConfig& config,
                      OpticalBackend backend) {
    if (backend == OpticalBackend::Cpu) {
        return simulate_optics_cpu(mask, config);
    }

#ifdef MINIOPC_ENABLE_CUDA
    return simulate_optics_cuda(mask, config);
#else
    throw std::runtime_error("CUDA OPC requested, but this build has no CUDA support");
#endif
}

Image make_print_error(const Image& target, const Image& printed) {
    Image error(target.width(), target.height());
    for (std::size_t index = 0; index < target.data().size(); ++index) {
        error.data()[index] = target.data()[index] - printed.data()[index];
    }
    return error;
}

Image average_neighborhood(const Image& error, std::size_t radius) {
    if (radius == 0) {
        return error;
    }

    Image correction(error.width(), error.height());
    for (std::size_t y = 0; y < error.height(); ++y) {
        const std::size_t begin_y = y > radius ? y - radius : 0;
        const std::size_t end_y = radius < error.height() - 1 - y
                                      ? y + radius
                                      : error.height() - 1;
        for (std::size_t x = 0; x < error.width(); ++x) {
            const std::size_t begin_x = x > radius ? x - radius : 0;
            const std::size_t end_x = radius < error.width() - 1 - x
                                          ? x + radius
                                          : error.width() - 1;
            float sum = 0.0F;
            std::size_t count = 0;
            for (std::size_t neighbor_y = begin_y; neighbor_y <= end_y; ++neighbor_y) {
                for (std::size_t neighbor_x = begin_x; neighbor_x <= end_x; ++neighbor_x) {
                    sum += error.at(neighbor_x, neighbor_y);
                    ++count;
                }
            }
            correction.at(x, y) = sum / static_cast<float>(count);
        }
    }
    return correction;
}

Image update_mask(const Image& mask, const Image& correction, float learning_rate) {
    Image updated(mask.width(), mask.height());
    for (std::size_t index = 0; index < mask.data().size(); ++index) {
        updated.data()[index] = std::clamp(
            mask.data()[index] + learning_rate * correction.data()[index], 0.0F, 1.0F);
    }
    return updated;
}

float simulate_mismatch(const Image& target,
                        const Image& mask,
                        const GaussianOpticsConfig& optics_config,
                        float resist_threshold,
                        OpticalBackend backend,
                        Image* printed) {
    const Image aerial = simulate_optics(mask, optics_config, backend);
    *printed = apply_threshold_resist(aerial, resist_threshold);
    return binary_mismatch_rate(target, *printed);
}

}  // namespace

OpcResult run_opc(const Image& target,
                  const GaussianOpticsConfig& optics_config,
                  float resist_threshold,
                  const OpcConfig& opc_config,
                  OpticalBackend backend) {
    return run_opc(target, target, optics_config, resist_threshold, opc_config, backend);
}

OpcResult run_opc(const Image& target,
                  const Image& initial_mask,
                  const GaussianOpticsConfig& optics_config,
                  float resist_threshold,
                  const OpcConfig& opc_config,
                  OpticalBackend backend) {
    validate_inputs(target, initial_mask, resist_threshold, opc_config);

    OpcResult result;
    Image current_mask = initial_mask;
    Image printed;
    float mismatch = simulate_mismatch(target, current_mask, optics_config,
                                       resist_threshold, backend, &printed);
    result.initial_mismatch_rate = mismatch;
    result.mismatch_history.push_back(mismatch);

    for (std::size_t iteration = 0; iteration < opc_config.iterations; ++iteration) {
        if (mismatch <= opc_config.convergence_tolerance) {
            break;
        }

        const Image error = make_print_error(target, printed);
        const Image correction = average_neighborhood(error, opc_config.correction_radius);
        current_mask = update_mask(current_mask, correction, opc_config.learning_rate);
        mismatch = simulate_mismatch(target, current_mask, optics_config,
                                     resist_threshold, backend, &printed);
        result.mismatch_history.push_back(mismatch);
        ++result.iterations_executed;
    }

    result.optimized_mask = current_mask;
    result.final_mismatch_rate = mismatch;
    return result;
}

}  // namespace miniopc
