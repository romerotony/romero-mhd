/// \file Adiabatic Euler HLLE flux with Roe-averaged wave speeds.

// Adapted from AthenaPK's adiabatic HLLE solver.
// Copyright (c) 2014 James M. Stone and other Athena++ contributors.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RSOLVERS_HYDRO_HLLE_HPP_
#define RSOLVERS_HYDRO_HLLE_HPP_

#include "riemann_common.hpp"

namespace Hydro {
template <>
struct Riemann<RiemannSolver::hlle> {
  /**
   * @brief Compute the Euler flux using Einfeldt's outer wave estimates.
   *
   * @param left Conserved state on the lower-index side of the face.
   * @param right Conserved state on the higher-index side of the face.
   * @param gamma Ideal-gas adiabatic index.
   * @param dir One-based face-normal axis.
   * @return Numerical flux of the conserved quantities along `dir`.
   */
  static KOKKOS_INLINE_FUNCTION ConservedState Solve(const ConservedState &left,
                                                     const ConservedState &right,
                                                     parthenon::Real gamma, int dir) {
    using namespace riemann_detail;
    const FaceState wl = Recover(left, gamma), wr = Recover(right, gamma);
    const Real root_l = Kokkos::sqrt(left[IDN]), root_r = Kokkos::sqrt(right[IDN]);
    const Real weight_l = root_l / (root_l + root_r), weight_r = 1 - weight_l;
    Real velocity_squared = 0;
    Real velocity[3];
    for (int axis = 0; axis < 3; ++axis) {
      velocity[axis] = weight_l * wl.velocity[axis] + weight_r * wr.velocity[axis];
      velocity_squared += velocity[axis] * velocity[axis];
    }
    const Real enthalpy = weight_l * (left[IEN] + wl.pressure) / left[IDN] +
                          weight_r * (right[IEN] + wr.pressure) / right[IDN];
    const Real sound = Kokkos::sqrt(
        Kokkos::max(Real(0), (gamma - 1) * (enthalpy - 0.5 * velocity_squared)));
    const Real vn = velocity[dir - 1];
    const Real sl = Kokkos::min(vn - sound, wl.NormalVelocity(dir) - wl.sound_speed);
    const Real sr = Kokkos::max(vn + sound, wr.NormalVelocity(dir) + wr.sound_speed);
    if (sl >= 0) return PhysicalFlux(left, wl, dir);
    if (sr <= 0) return PhysicalFlux(right, wr, dir);

    const ConservedState fl = PhysicalFlux(left, wl, dir);
    const ConservedState fr = PhysicalFlux(right, wr, dir);
    ConservedState flux{};
    for (int n = 0; n < NVAR; ++n) {
      flux[n] = (sr * fl[n] - sl * fr[n] + sl * sr * (right[n] - left[n])) / (sr - sl);
    }
    return flux;
  }
};
} // namespace Hydro

#endif // RSOLVERS_HYDRO_HLLE_HPP_
