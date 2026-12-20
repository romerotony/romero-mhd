/// \file Ideal-MHD local Lax–Friedrichs solver.

#ifndef RSOLVERS_MHD_LLF_HPP_
#define RSOLVERS_MHD_LLF_HPP_

#include "mhd_common.hpp"

namespace Hydro::mhd {
/**
 * @brief Compute the LLF flux for the ideal-MHD part of the Riemann problem.
 * @param face Left and right states with a shared face-normal magnetic field.
 * @return Numerical ideal-MHD flux.
 */
KOKKOS_INLINE_FUNCTION MhdState SolveLLF(const RiemannFace &face) {
  const Real speed = Kokkos::max(-face.sl, face.sr);
  MhdState flux{};
  for (std::size_t n = 0; n < flux.size(); ++n) {
    flux[n] = 0.5 * (face.fl[n] + face.fr[n] - speed * (face.ur[n] - face.ul[n]));
  }
  return flux;
}
} // namespace Hydro::mhd

#endif // RSOLVERS_MHD_LLF_HPP_
