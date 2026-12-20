# Architecture settings adapted from AthenaPK.
include("${CMAKE_CURRENT_LIST_DIR}/amd24.cmake")
set(CMAKE_CXX_COMPILER "${CMAKE_CURRENT_LIST_DIR}/../external/Kokkos/bin/nvcc_wrapper"
    CACHE FILEPATH "Use Kokkos nvcc_wrapper for CUDA builds")
set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Enable CUDA")
set(Kokkos_ARCH_HOPPER90 ON CACHE BOOL "Target NVIDIA H200 GPUs")
