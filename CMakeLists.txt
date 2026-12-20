# romero-mhd - a performance-portable hydrodynamics code
# Copyright (c) 2020-2023, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-Clause License (the "LICENSE");
#
# Minimal framework adapted from AthenaPK; physics is added incrementally.
cmake_minimum_required(VERSION 3.22)

foreach(dependency IN ITEMS parthenon Kokkos)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/${dependency}/CMakeLists.txt")
    message(FATAL_ERROR
      "Missing ${dependency}. Run: git submodule update --init external/Kokkos external/parthenon")
  endif()
endforeach()

include(external/parthenon/cmake/MachineCfg.cmake)
project(romero-mhd VERSION 0.1.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not supported. Use cmake -S . -B build.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    Debug Release MinSizeRel RelWithDebInfo)
endif()

# Build Kokkos through Parthenon using the sibling submodule.
set(Kokkos_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/external/Kokkos")
set(PARTHENON_ENABLE_TESTING OFF CACHE BOOL "Build Parthenon tests")
set(PARTHENON_ENABLE_PYTHON_MODULE_CHECK OFF CACHE BOOL "Check Python test dependencies")
set(PARTHENON_DISABLE_EXAMPLES ON CACHE BOOL "Skip Parthenon examples")
set(PARTHENON_DISABLE_SPARSE ON CACHE BOOL "Disable unused sparse fields")
set(PARTHENON_DISABLE_OPENMP ON CACHE BOOL "Disable OpenMP")

# Enable MPI and parallel HDF5 output by default, as in AthenaPK.
# These cache defaults may be overridden with -D options.
set(PARTHENON_DISABLE_MPI OFF CACHE BOOL "Disable MPI")
set(PARTHENON_DISABLE_HDF5 OFF CACHE BOOL "Disable HDF5 output")
set(PARTHENON_DISABLE_OPENPMD ON CACHE BOOL "Disable openPMD output")

add_subdirectory(external/parthenon parthenon)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_subdirectory(src)
