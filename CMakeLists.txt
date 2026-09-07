cmake_minimum_required(VERSION 3.21)

project(MiniOPC-CUDA VERSION 0.1.0 LANGUAGES CXX)

option(MINIOPC_ENABLE_CUDA "Build the CUDA components" OFF)

add_library(miniopc
    src/image.cpp
    src/layout.cpp
    src/optics_cpu.cpp
    src/resist_cpu.cpp
    src/metrics.cpp
    src/io.cpp
    src/opc.cpp
)

target_compile_features(miniopc PUBLIC cxx_std_17)
target_include_directories(miniopc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
    # GCC 8 provides C++17 filesystem support in a separate runtime library.
    target_link_libraries(miniopc PUBLIC stdc++fs)
endif()

if(MINIOPC_ENABLE_CUDA)
    set(MINIOPC_CUDA_ARCHITECTURES "80" CACHE STRING
        "CUDA architectures used to build MiniOPC-CUDA")
    if(MINIOPC_CUDA_ARCHITECTURES STREQUAL "")
        message(FATAL_ERROR "MINIOPC_CUDA_ARCHITECTURES must not be empty")
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    target_sources(miniopc PRIVATE cuda/optics_cuda.cu)
    target_link_libraries(miniopc PUBLIC CUDA::cudart CUDA::cufft)
    target_compile_definitions(miniopc PUBLIC MINIOPC_ENABLE_CUDA=1)
    set_target_properties(miniopc PROPERTIES
        CUDA_ARCHITECTURES "${MINIOPC_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
    )
endif()

add_executable(miniopc_demo apps/miniopc_demo.cpp)
target_link_libraries(miniopc_demo PRIVATE miniopc)

add_executable(miniopc_benchmark benchmarks/benchmark.cpp)
target_link_libraries(miniopc_benchmark PRIVATE miniopc)

include(CTest)
if(BUILD_TESTING)
    add_executable(miniopc_fft_size_test tests/fft_size_test.cpp)
    target_link_libraries(miniopc_fft_size_test PRIVATE miniopc)
    add_test(NAME miniopc_fft_size_test COMMAND miniopc_fft_size_test)

    add_executable(miniopc_smoke_test tests/smoke_test.cpp)
    target_link_libraries(miniopc_smoke_test PRIVATE miniopc)
    add_test(NAME miniopc_smoke_test COMMAND miniopc_smoke_test)

    add_executable(miniopc_opc_test tests/opc_test.cpp)
    target_link_libraries(miniopc_opc_test PRIVATE miniopc)
    add_test(NAME miniopc_opc_test COMMAND miniopc_opc_test)

    if(MINIOPC_ENABLE_CUDA)
        add_executable(miniopc_cuda_optics_test tests/cuda_optics_test.cpp)
        target_link_libraries(miniopc_cuda_optics_test PRIVATE miniopc)
        add_test(NAME miniopc_cuda_optics_test COMMAND miniopc_cuda_optics_test)
        set_tests_properties(miniopc_cuda_optics_test PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(miniopc_cuda_opc_test tests/cuda_opc_test.cpp)
        target_link_libraries(miniopc_cuda_opc_test PRIVATE miniopc)
        add_test(NAME miniopc_cuda_opc_test COMMAND miniopc_cuda_opc_test)
        set_tests_properties(miniopc_cuda_opc_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
