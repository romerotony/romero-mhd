/// \file Host-side validation and construction of adiabatic conserved states.

#include "adiabatic_hydro.hpp"

#include <cmath>

#include "interface/state_descriptor.hpp"

namespace Hydro {

ConservedState MakeConservedState(const parthenon::StateDescriptor &pkg,
                                  parthenon::Real density, parthenon::Real pressure,
                                  parthenon::Real v1, parthenon::Real v2,
                                  parthenon::Real v3) {
  using parthenon::Real;
  const Real gamma = pkg.Param<Real>("AdiabaticIndex");
  PARTHENON_REQUIRE_THROWS(std::isfinite(density) && density > 0.0 &&
                               std::isfinite(pressure) && pressure > 0.0,
                           "Euler gas density and pressure must be finite and positive");
  const ConservedState state = MakeConservedState(gamma, density, pressure, v1, v2, v3);
  PARTHENON_REQUIRE_THROWS(std::isfinite(state[IEN]), "Euler gas energy must be finite");
  return state;
}

} // namespace Hydro
