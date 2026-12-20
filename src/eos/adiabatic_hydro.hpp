/// \file Fluid state layouts and ideal-gas equation of state.

#ifndef EOS_ADIABATIC_HYDRO_HPP_
#define EOS_ADIABATIC_HYDRO_HPP_

#include <Kokkos_Array.hpp>

#include "basic_types.hpp"

namespace parthenon {
class StateDescriptor;
}

namespace Hydro {

enum Conserved { IDN = 0, IM1, IM2, IM3, IEN, NVAR };
enum Magnetic { IB1 = NVAR, IB2, IB3, IPS, NMHD };
using ConservedState = Kokkos::Array<parthenon::Real, NVAR>;
using MhdState = Kokkos::Array<parthenon::Real, IPS>;
using GlmState = Kokkos::Array<parthenon::Real, NMHD>;

/**
 * @brief Compute magnetic energy density in units with magnetic permeability one.
 *
 * @param b1 Magnetic field along x1.
 * @param b2 Magnetic field along x2.
 * @param b3 Magnetic field along x3.
 * @return Magnetic energy density.
 */
KOKKOS_INLINE_FUNCTION parthenon::Real
MagneticEnergy(parthenon::Real b1, parthenon::Real b2, parthenon::Real b3) {
  return 0.5 * (b1 * b1 + b2 * b2 + b3 * b3);
}

/**
 * @brief Recover gas pressure from total energy density.
 *
 * @param u Conserved cell state with positive density.
 * @param gamma Ideal-gas adiabatic index.
 * @return Thermal gas pressure.
 */
template <std::size_t size>
KOKKOS_INLINE_FUNCTION parthenon::Real
GasPressure(const Kokkos::Array<parthenon::Real, size> &u, parthenon::Real gamma) {
  const double kinetic =
      0.5 * (u[IM1] * u[IM1] + u[IM2] * u[IM2] + u[IM3] * u[IM3]) / u[IDN];
  double thermal = u[IEN] - kinetic;
  if constexpr (size >= IPS) {
    thermal -= MagneticEnergy(u[IB1], u[IB2], u[IB3]);
  }
  return (gamma - 1) * thermal;
}

/**
 * @brief Convert one conserved cell state to primitive values.
 *
 * @param u Conserved cell state with positive density.
 * @param gamma Ideal-gas adiabatic index.
 * @return Density, velocity, pressure, and any magnetic and cleaning components.
 */
template <std::size_t size>
KOKKOS_INLINE_FUNCTION Kokkos::Array<parthenon::Real, size>
ToPrimitive(const Kokkos::Array<parthenon::Real, size> &u, parthenon::Real gamma) {
  const parthenon::Real rho = u[IDN];
  Kokkos::Array<parthenon::Real, size> w = u;
  w[IM1] = u[IM1] / rho;
  w[IM2] = u[IM2] / rho;
  w[IM3] = u[IM3] / rho;
  w[IEN] = GasPressure(u, gamma);
  return w;
}

/**
 * @brief Build a conserved state from validated density, pressure, and velocity.
 *
 * @param gamma Ideal-gas adiabatic index, greater than one.
 * @param density Gas mass density.
 * @param pressure Thermal gas pressure.
 * @param v1 Velocity along x1.
 * @param v2 Velocity along x2.
 * @param v3 Velocity along x3.
 * @return Density, three momentum densities, and total energy density.
 */
KOKKOS_INLINE_FUNCTION ConservedState MakeConservedState(
    parthenon::Real gamma, parthenon::Real density, parthenon::Real pressure,
    parthenon::Real v1, parthenon::Real v2, parthenon::Real v3) {
  const parthenon::Real m1 = density * v1, m2 = density * v2, m3 = density * v3;
  const double energy = pressure / (gamma - 1.0) + 0.5 * (m1 * v1 + m2 * v2 + m3 * v3);
  return {density, m1, m2, m3, energy};
}

/**
 * @brief Convert a primitive state to conserved variables.
 *
 * @param w Density, velocity, pressure, and any magnetic and cleaning components.
 * @param gamma Ideal-gas adiabatic index.
 * @return Conserved state, with total energy excluding the GLM scalar.
 */
template <std::size_t size>
KOKKOS_INLINE_FUNCTION Kokkos::Array<parthenon::Real, size>
FromPrimitive(const Kokkos::Array<parthenon::Real, size> &w, parthenon::Real gamma) {
  const ConservedState gas =
      MakeConservedState(gamma, w[IDN], w[IEN], w[IM1], w[IM2], w[IM3]);
  Kokkos::Array<parthenon::Real, size> u = w;
  for (int n = 0; n < NVAR; ++n)
    u[n] = gas[n];
  if constexpr (size >= IPS) {
    u[IEN] += MagneticEnergy(w[IB1], w[IB2], w[IB3]);
  }
  return u;
}

/**
 * @brief Build a conserved state on the host using the Hydro package's adiabatic index.
 *
 * @param pkg Hydro descriptor containing `AdiabaticIndex`.
 * @param density Gas mass density; must be finite and positive.
 * @param pressure Thermal gas pressure; must be finite and positive.
 * @param v1 Velocity along x1.
 * @param v2 Velocity along x2.
 * @param v3 Velocity along x3.
 * @return Density, three momentum densities, and total energy density.
 */
ConservedState MakeConservedState(const parthenon::StateDescriptor &pkg,
                                  parthenon::Real density, parthenon::Real pressure,
                                  parthenon::Real v1, parthenon::Real v2,
                                  parthenon::Real v3);

} // namespace Hydro

#endif // EOS_ADIABATIC_HYDRO_HPP_
