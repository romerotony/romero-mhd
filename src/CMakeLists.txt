# Copyright (c) 2020-2021, AthenaPK Collaboration. All rights reserved.
# Licensed under the 3-Clause License (the "LICENSE");

add_library(hydro_state STATIC
  hydro/hydro.cpp
  hydro/hydro_driver.cpp
  hydro/ctmhd/ctmhd.cpp
  hydro/srcterms/constant_accel.cpp
  bvals/boundary_conditions_romero_mhd.cpp
  eos/adiabatic_hydro.cpp
  pgen/brio_wu.cpp
  pgen/cpaw.cpp
  pgen/orszag_tang.cpp
  pgen/rt.cpp
  pgen/sod.cpp
)
target_include_directories(hydro_state PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(hydro_state PUBLIC parthenon)

add_executable(romero-mhd main.cpp)
target_link_libraries(romero-mhd PRIVATE hydro_state)
