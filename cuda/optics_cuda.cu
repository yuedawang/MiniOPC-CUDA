#include "miniopc/optics.hpp"

#include "miniopc/detail/fft_size.hpp"

#include "kernels.cuh"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace miniopc {

namespace cuda_detail {

__global__ void prepare_real_to_complex(const float* input,
                                        std::size_t input_width,
                                        std::size_t input_height,
                                        std::size_t padded_width,
                                        cufftComplex* output) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
    const std::size_t input_element_count = input_width * input_height;
    if (index >= input_element_count) {
        return;
    }

    const std::size_t x = index % input_width;
    const std::size_t y = index / input_width;
    output[y * padded_width + x] = make_cuFloatComplex(input[index], 0.0F);
}

__global__ void multiply_complex(cufftComplex* left,
                                 const cufftComplex* right,
                                 std::size_t element_count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
    if (index >= element_count) {
        return;
    }

    const cufftComplex left_value = left[index];
    const cufftComplex right_value = right[index];
    left[index] = make_cuFloatComplex(
        left_value.x * right_value.x - left_value.y * right_value.y,
        left_value.x * right_value.y + left_value.y * right_value.x);
}

__global__ void crop_normalize_and_square(const cufftComplex* convolved_field,
                                          std::size_t padded_width,
                                          std::size_t output_width,
                                          std::size_t output_height,
                                          std::size_t crop_x,
                                          std::size_t crop_y,
                                          float inverse_scale,
                                          float* intensity) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
    const std::size_t output_element_count = output_width * output_height;
    if (index >= output_element_count) {
        return;
    }

    const std::size_t x = index % output_width;
    const std::size_t y = index / output_width;
    const std::size_t padded_index =
        (y + crop_y) * padded_width + (x + crop_x);
    const float field = convolved_field[padded_index].x * inverse_scale;
    intensity[index] = field * field;
}

}  // namespace cuda_detail

namespace {

constexpr unsigned int threads_per_block = 256;

const char* cufft_error_name(cufftResult status) {
    switch (status) {
        case CUFFT_SUCCESS:
            return "CUFFT_SUCCESS";
        case CUFFT_INVALID_PLAN:
            return "CUFFT_INVALID_PLAN";
        case CUFFT_ALLOC_FAILED:
            return "CUFFT_ALLOC_FAILED";
        case CUFFT_INVALID_TYPE:
            return "CUFFT_INVALID_TYPE";
        case CUFFT_INVALID_VALUE:
            return "CUFFT_INVALID_VALUE";
        case CUFFT_INTERNAL_ERROR:
            return "CUFFT_INTERNAL_ERROR";
        case CUFFT_EXEC_FAILED:
            return "CUFFT_EXEC_FAILED";
        case CUFFT_SETUP_FAILED:
            return "CUFFT_SETUP_FAILED";
        case CUFFT_INVALID_SIZE:
            return "CUFFT_INVALID_SIZE";
        case CUFFT_UNALIGNED_DATA:
            return "CUFFT_UNALIGNED_DATA";
        default:
            return "unknown cuFFT error";
    }
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 cudaGetErrorString(status));
    }
}

void check_cufft(cufftResult status, const char* operation) {
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 cufft_error_name(status) + " (code " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

std::size_t checked_product(std::size_t left,
                            std::size_t right,
                            const char* description) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(std::string(description) + " is too large");
    }
    return left * right;
}

unsigned int block_count(std::size_t element_count) {
    const std::size_t blocks = element_count / threads_per_block +
                               (element_count % threads_per_block != 0 ? 1 : 0);
    if (blocks > std::numeric_limits<unsigned int>::max()) {
        throw std::invalid_argument("CUDA launch grid is too large");
    }
    return static_cast<unsigned int>(blocks);
}

class DeviceMemory {
public:
    DeviceMemory(std::size_t byte_count, const char* description) {
        check_cuda(cudaMalloc(&pointer_, byte_count), description);
    }

    ~DeviceMemory() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;

    void* get() const noexcept {
        return pointer_;
    }

    void free_checked() {
        check_cuda(cudaFree(pointer_), "cudaFree");
        pointer_ = nullptr;
    }

private:
    void* pointer_ = nullptr;
};

class CufftPlan {
public:
    CufftPlan(int height, int width) {
        check_cufft(cufftPlan2d(&plan_, height, width, CUFFT_C2C),
                    "cufftPlan2d");
        valid_ = true;
    }

    ~CufftPlan() {
        if (valid_) {
            cufftDestroy(plan_);
        }
    }

    CufftPlan(const CufftPlan&) = delete;
    CufftPlan& operator=(const CufftPlan&) = delete;

    cufftHandle get() const noexcept {
        return plan_;
    }

    void destroy_checked() {
        check_cufft(cufftDestroy(plan_), "cufftDestroy");
        valid_ = false;
    }

private:
    cufftHandle plan_{};
    bool valid_ = false;
};

void require_cuda_device() {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count == 0) {
        throw std::runtime_error("No CUDA device is available");
    }
}

}  // namespace

bool cuda_device_available() {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    return device_count > 0;
}

Image simulate_optics_cuda(const Image& mask, const GaussianOpticsConfig& config) {
    require_cuda_device();
    const Image kernel = make_gaussian_kernel(config);

    if (mask.width() == 0 || mask.height() == 0) {
        return Image(mask.width(), mask.height());
    }

    // Both inputs start at padded coordinate (0, 0), without a circular shift.
    // Full linear convolution needs W + K - 1 samples in each dimension, and
    // the centered symmetric-Gaussian CPU result starts at (radius, radius).
    const std::size_t required_width =
        detail::checked_linear_convolution_extent(mask.width(), kernel.width());
    const std::size_t required_height =
        detail::checked_linear_convolution_extent(mask.height(), kernel.height());
    // Larger FFT extents are safe because both input buffers are zeroed below.
    const std::size_t fft_width = detail::next_fft_friendly_size(required_width);
    const std::size_t fft_height = detail::next_fft_friendly_size(required_height);
    if (fft_width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        fft_height > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("cuFFT dimensions exceed the supported integer range");
    }

    const std::size_t mask_element_count =
        checked_product(mask.width(), mask.height(), "Mask element count");
    const std::size_t kernel_element_count =
        checked_product(kernel.width(), kernel.height(), "Kernel element count");
    const std::size_t fft_element_count =
        checked_product(fft_width, fft_height, "FFT element count");
    const std::size_t mask_byte_count =
        checked_product(mask_element_count, sizeof(float), "Mask allocation");
    const std::size_t kernel_byte_count =
        checked_product(kernel_element_count, sizeof(float), "Kernel allocation");
    const std::size_t complex_byte_count =
        checked_product(fft_element_count, sizeof(cufftComplex), "FFT allocation");

    DeviceMemory device_mask(mask_byte_count, "cudaMalloc for mask");
    DeviceMemory device_kernel(kernel_byte_count, "cudaMalloc for Gaussian kernel");
    DeviceMemory device_mask_fft(complex_byte_count, "cudaMalloc for mask FFT");
    DeviceMemory device_kernel_fft(complex_byte_count, "cudaMalloc for kernel FFT");
    DeviceMemory device_intensity(mask_byte_count, "cudaMalloc for intensity");

    check_cuda(cudaMemcpy(device_mask.get(), mask.data().data(), mask_byte_count,
                          cudaMemcpyHostToDevice),
               "cudaMemcpy mask to device");
    check_cuda(cudaMemcpy(device_kernel.get(), kernel.data().data(), kernel_byte_count,
                          cudaMemcpyHostToDevice),
               "cudaMemcpy Gaussian kernel to device");
    check_cuda(cudaMemset(device_mask_fft.get(), 0, complex_byte_count),
               "cudaMemset mask FFT buffer");
    check_cuda(cudaMemset(device_kernel_fft.get(), 0, complex_byte_count),
               "cudaMemset kernel FFT buffer");

    cuda_detail::prepare_real_to_complex<<<block_count(mask_element_count),
                                           threads_per_block>>>(
        static_cast<const float*>(device_mask.get()), mask.width(), mask.height(),
        fft_width, static_cast<cufftComplex*>(device_mask_fft.get()));
    check_cuda(cudaGetLastError(), "Mask preparation kernel launch");

    cuda_detail::prepare_real_to_complex<<<block_count(kernel_element_count),
                                           threads_per_block>>>(
        static_cast<const float*>(device_kernel.get()), kernel.width(), kernel.height(),
        fft_width, static_cast<cufftComplex*>(device_kernel_fft.get()));
    check_cuda(cudaGetLastError(), "Gaussian kernel preparation kernel launch");

    CufftPlan plan(static_cast<int>(fft_height), static_cast<int>(fft_width));
    check_cufft(cufftExecC2C(plan.get(),
                             static_cast<cufftComplex*>(device_mask_fft.get()),
                             static_cast<cufftComplex*>(device_mask_fft.get()),
                             CUFFT_FORWARD),
                "cuFFT forward transform of mask");
    check_cufft(cufftExecC2C(plan.get(),
                             static_cast<cufftComplex*>(device_kernel_fft.get()),
                             static_cast<cufftComplex*>(device_kernel_fft.get()),
                             CUFFT_FORWARD),
                "cuFFT forward transform of Gaussian kernel");

    cuda_detail::multiply_complex<<<block_count(fft_element_count),
                                    threads_per_block>>>(
        static_cast<cufftComplex*>(device_mask_fft.get()),
        static_cast<const cufftComplex*>(device_kernel_fft.get()),
        fft_element_count);
    check_cuda(cudaGetLastError(), "Frequency-domain multiplication kernel launch");

    check_cufft(cufftExecC2C(plan.get(),
                             static_cast<cufftComplex*>(device_mask_fft.get()),
                             static_cast<cufftComplex*>(device_mask_fft.get()),
                             CUFFT_INVERSE),
                "cuFFT inverse transform");

    const float inverse_scale = 1.0F / static_cast<float>(fft_element_count);
    cuda_detail::crop_normalize_and_square<<<block_count(mask_element_count),
                                            threads_per_block>>>(
        static_cast<const cufftComplex*>(device_mask_fft.get()), fft_width,
        mask.width(), mask.height(), config.kernel_radius, config.kernel_radius,
        inverse_scale, static_cast<float*>(device_intensity.get()));
    check_cuda(cudaGetLastError(), "Intensity kernel launch");

    Image intensity(mask.width(), mask.height());
    check_cuda(cudaMemcpy(intensity.data().data(), device_intensity.get(), mask_byte_count,
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy intensity to host");

    plan.destroy_checked();
    device_intensity.free_checked();
    device_kernel_fft.free_checked();
    device_mask_fft.free_checked();
    device_kernel.free_checked();
    device_mask.free_checked();
    return intensity;
}

}  // namespace miniopc
