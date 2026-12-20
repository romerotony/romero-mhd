/// \file Shared Euler state and flux helpers for the Riemann solvers.

#ifndef RSOLVERS_RIEMANN_COMMON_HPP_
#define RSOLVERS_RIEMANN_COMMON_HPP_

#include "eos/adiabatic_hydro.hpp"

namespace Hydro {

enum class RiemannSolver { llf, hllc, hlld, hlle };
template <RiemannSolver solver>
struct Riemann;

namespace riemann_detail {
using parthenon::Real;

struct FaceState {
  Real velocity[3];
  Real pressure, sound_speed;

  /**
   * @brief Select the face-normal velocity component.
   *
   * @param dir One-based face-normal axis (1, 2, or 3).
   * @return Signed velocity component along `dir`.
   */
  KOKKOS_INLINE_FUNCTION Real NormalVelocity(int dir) const { return velocity[dir - 1]; }
  /**
   * @brief Estimate the largest absolute Euler wave speed.
   *
   * @param dir One-based axis (1, 2, or 3).
   * @return Absolute normal velocity plus sound speed.
   */
  KOKKOS_INLINE_FUNCTION Real SignalSpeed(int dir) const {
    return Kokkos::abs(NormalVelocity(dir)) + sound_speed;
  }
};

/**
 * @brief Recover local quantities from one conserved state.
 *
 * @param u Conserved state with positive density and pressure.
 * @param gamma Ideal-gas adiabatic index.
 * @return Velocity, pressure, and sound speed.
 */
KOKKOS_INLINE_FUNCTION FaceState Recover(const ConservedState &u, Real gamma) {
  const Real vx = u[IM1] / u[IDN];
  const Real vy = u[IM2] / u[IDN];
  const Real vz = u[IM3] / u[IDN];
  const Real p = GasPressure(u, gamma);
  return {{vx, vy, vz}, p, Kokkos::sqrt(gamma * p / u[IDN])};
}

/**
 * @brief Evaluate the physical Euler flux of one state.
 *
 * @param u Conserved state to evaluate.
 * @param w Face-local quantities recovered from `u`.
 * @param dir One-based face-normal axis (1, 2, or 3).
 * @return Physical flux of the conserved quantities along `dir`.
 */
KOKKOS_INLINE_FUNCTION ConservedState PhysicalFlux(const ConservedState &u,
                                                   const FaceState &w, int dir) {
  const int normal = IM1 + dir - 1;
  const Real vn = w.NormalVelocity(dir);
  ConservedState flux{u[normal], u[IM1] * vn, u[IM2] * vn, u[IM3] * vn,
                      (u[IEN] + w.pressure) * vn};
  flux[normal] += w.pressure;
  return flux;
}
} // namespace riemann_detail
} // namespace Hydro

#endif // RSOLVERS_RIEMANN_COMMON_HPP_
