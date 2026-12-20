/// \file Shared ideal-MHD face states, wave speeds, and fluxes.

// Adapted from AthenaPK's GLM-MHD LLF solver.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Copyright (c) 2020, James M. Stone and the Athena code team.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RSOLVERS_MHD_COMMON_HPP_
#define RSOLVERS_MHD_COMMON_HPP_

#include "eos/adiabatic_hydro.hpp"

namespace Hydro::mhd {
using parthenon::Real;

/**
 * @brief Compute the fast magnetosonic speed along one axis.
 * @param w Primitive MHD state.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based axis.
 * @return Fast magnetosonic speed relative to the fluid.
 */
KOKKOS_INLINE_FUNCTION Real FastSpeed(const MhdState &w, Real gamma, int dir) {
  const int transverse1 = IB1 + dir % 3;
  const int transverse2 = IB1 + (dir + 1) % 3;
  const Real sound2 = gamma * w[IEN] / w[IDN];
  const Real normal = w[IB1 + dir - 1];
  const Real normal2 = normal * normal / w[IDN];
  const Real transverse2_sum =
      (w[transverse1] * w[transverse1] + w[transverse2] * w[transverse2]) / w[IDN];
  const Real difference = sound2 - normal2 - transverse2_sum;
  const Real fast2 =
      0.5 * (sound2 + normal2 + transverse2_sum +
             Kokkos::sqrt(difference * difference + 4 * sound2 * transverse2_sum));
  return Kokkos::sqrt(fast2);
}

/**
 * @brief Compute the largest absolute physical wave speed along one axis.
 * @param w Primitive MHD state.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based axis.
 * @return Normal fluid speed magnitude plus fast magnetosonic speed.
 */
KOKKOS_INLINE_FUNCTION Real SignalSpeed(const MhdState &w, Real gamma, int dir) {
  return Kokkos::abs(w[IM1 + dir - 1]) + FastSpeed(w, gamma, dir);
}

struct RiemannFace {
  MhdState wl, wr, ul, ur, fl, fr;
  Real sl, sr;
  int dir;
};

/**
 * @brief Estimate outer MHD wave speeds along the face normal.
 *
 * @param wl Left primitive state.
 * @param wr Right primitive state.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based face normal.
 * @return Left and right fast-wave bounds.
 */
KOKKOS_INLINE_FUNCTION Kokkos::Array<Real, 2>
WaveBounds(const MhdState &wl, const MhdState &wr, Real gamma, int dir) {
  const int velocity = IM1 + dir - 1;
  const Real cfl = FastSpeed(wl, gamma, dir), cfr = FastSpeed(wr, gamma, dir);
  return {Kokkos::min(wl[velocity] - cfl, wr[velocity] - cfr),
          Kokkos::max(wl[velocity] + cfl, wr[velocity] + cfr)};
}

/**
 * @brief Evaluate the ideal-MHD flux using the shared normal magnetic field.
 * @param u Conserved MHD state.
 * @param w Corresponding primitive state with the shared normal field.
 * @param dir One-based face normal.
 * @return Physical ideal-MHD flux.
 */
KOKKOS_INLINE_FUNCTION MhdState PhysicalFlux(const MhdState &u, const MhdState &w,
                                             int dir) {
  const Real vn = w[IM1 + dir - 1], bn = w[IB1 + dir - 1];
  const Real pressure = w[IEN] + MagneticEnergy(w[IB1], w[IB2], w[IB3]);
  MhdState flux{};
  flux[IDN] = u[IDN] * vn;
  Real v_dot_b = 0;
  for (int axis = 0; axis < 3; ++axis) {
    flux[IM1 + axis] = u[IM1 + axis] * vn - bn * w[IB1 + axis];
    flux[IB1 + axis] = w[IB1 + axis] * vn - bn * w[IM1 + axis];
    v_dot_b += w[IM1 + axis] * w[IB1 + axis];
  }
  flux[IM1 + dir - 1] += pressure;
  flux[IEN] = (u[IEN] + pressure) * vn - bn * v_dot_b;
  return flux;
}

/**
 * @brief Prepare the ideal-MHD Riemann problem after setting the shared normal field.
 * @param wl Left primitive state.
 * @param wr Right primitive state.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based face normal.
 * @param sl Lower fast-wave bound.
 * @param sr Upper fast-wave bound.
 * @return Face states, physical fluxes, and wave bounds for the solver.
 */
KOKKOS_INLINE_FUNCTION RiemannFace MakeRiemannFace(const MhdState &wl, const MhdState &wr,
                                                   Real gamma, int dir, Real sl,
                                                   Real sr) {
  const MhdState ul = FromPrimitive(wl, gamma), ur = FromPrimitive(wr, gamma);
  return {wl, wr, ul, ur, PhysicalFlux(ul, wl, dir), PhysicalFlux(ur, wr, dir),
          sl, sr, dir};
}
} // namespace Hydro::mhd

#endif // RSOLVERS_MHD_COMMON_HPP_
