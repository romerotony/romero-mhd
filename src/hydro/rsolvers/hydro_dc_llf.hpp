/// \file Local Lax–Friedrichs (Rusanov) numerical flux.

#ifndef RSOLVERS_HYDRO_DC_LLF_HPP_
#define RSOLVERS_HYDRO_DC_LLF_HPP_

#include "riemann_common.hpp"

namespace Hydro {
template <>
struct Riemann<RiemannSolver::llf> {
  /**
   * @brief Compute the Rusanov flux using the largest signal speed at the face.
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
    const ConservedState fl = PhysicalFlux(left, wl, dir);
    const ConservedState fr = PhysicalFlux(right, wr, dir);
    const Real a = Kokkos::max(wl.SignalSpeed(dir), wr.SignalSpeed(dir));
    ConservedState flux{};
    for (int n = 0; n < NVAR; ++n) {
      flux[n] = 0.5 * (fl[n] + fr[n] - a * (right[n] - left[n]));
    }
    return flux;
  }
};
} // namespace Hydro

#endif // RSOLVERS_HYDRO_DC_LLF_HPP_
