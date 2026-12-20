/// \file Adiabatic HLLC flux with an explicit contact wave.

// Adapted from AthenaPK's adiabatic HLLC solver.
// Copyright (c) 2014 James M. Stone and other Athena++ contributors.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RSOLVERS_HYDRO_HLLC_HPP_
#define RSOLVERS_HYDRO_HLLC_HPP_

#include "riemann_common.hpp"

namespace Hydro {
template <>
struct Riemann<RiemannSolver::hllc> {
  /**
   * @brief Compute the HLLC flux using outer waves and the contact wave.
   *
   * @param left Conserved state on the lower-index side of the face.
   * @param right Conserved state on the higher-index side of the face.
   * @param gamma Ideal-gas adiabatic index.
   * @param dir One-based face-normal axis (1, 2, or 3).
   * @return Numerical flux of the conserved quantities along `dir`.
   */
  static KOKKOS_INLINE_FUNCTION ConservedState Solve(const ConservedState &left,
                                                     const ConservedState &right,
                                                     parthenon::Real gamma, int dir) {
    using namespace riemann_detail;
    const FaceState wl = Recover(left, gamma), wr = Recover(right, gamma);
    const Real vl = wl.NormalVelocity(dir), vr = wr.NormalVelocity(dir);
    // PVRS pressure estimate and shock-corrected outer wave speeds (Toro).
    const Real rho_avg = 0.5 * (left[IDN] + right[IDN]);
    const Real c_avg = 0.5 * (wl.sound_speed + wr.sound_speed);
    const Real pmid = 0.5 * (wl.pressure + wr.pressure + (vl - vr) * rho_avg * c_avg);
    const Real shock = (gamma + 1) / (2 * gamma);
    const Real ql =
        pmid > wl.pressure ? Kokkos::sqrt(1 + shock * (pmid / wl.pressure - 1)) : Real(1);
    const Real qr =
        pmid > wr.pressure ? Kokkos::sqrt(1 + shock * (pmid / wr.pressure - 1)) : Real(1);
    const Real sl = vl - wl.sound_speed * ql;
    const Real sr = vr + wr.sound_speed * qr;
    if (sl >= 0) return PhysicalFlux(left, wl, dir);
    if (sr <= 0) return PhysicalFlux(right, wr, dir);

    const Real ml = left[IDN] * (vl - sl), mr = right[IDN] * (sr - vr);
    const Real tl = wl.pressure + ml * vl, tr = wr.pressure - mr * vr;
    const Real sm = (tl - tr) / (ml + mr);
    const Real pstar = Kokkos::max(Real(0), (ml * tr + mr * tl) / (ml + mr));

    // Blend the chosen outer-wave flux with the contact contribution.
    const bool use_left = sm >= 0;
    const ConservedState &u = use_left ? left : right;
    const Real s = use_left ? sl : sr;
    const Real weight = sm / (sm - s);
    ConservedState flux = PhysicalFlux(u, use_left ? wl : wr, dir);
    for (int n = 0; n < NVAR; ++n)
      flux[n] = weight * (flux[n] - s * u[n]);
    const Real contact = (-s / (sm - s)) * pstar;
    flux[IM1 + dir - 1] += contact;
    flux[IEN] += contact * sm;
    return flux;
  }
};
} // namespace Hydro

#endif // RSOLVERS_HYDRO_HLLC_HPP_
