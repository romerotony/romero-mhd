/// \file GLM cleaning waves for ideal-MHD Riemann solvers.

// Adapted from AthenaPK's GLM-MHD LLF solver.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Copyright (c) 2020, James M. Stone and the Athena code team.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RSOLVERS_GLMMHD_HPP_
#define RSOLVERS_GLMMHD_HPP_

#include "mhd_common.hpp"

namespace Hydro::glmmhd {
using parthenon::Real;

/**
 * @brief Solve the GLM waves and pass the shared normal field to an ideal-MHD solver.
 * @param left Conserved state on the lower-index side.
 * @param right Conserved state on the higher-index side.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based face normal.
 * @param cleaning_speed Positive GLM wave speed shared across the mesh.
 * @return MHD flux with the normal field and cleaning fluxes inserted.
 */
template <MhdState (*Solve)(const mhd::RiemannFace &)>
KOKKOS_INLINE_FUNCTION GlmState SolveGLM(const GlmState &left, const GlmState &right,
                                         Real gamma, int dir, Real cleaning_speed) {
  MhdState ul, ur;
  for (std::size_t n = 0; n < ul.size(); ++n) {
    ul[n] = left[n];
    ur[n] = right[n];
  }
  MhdState wl = ToPrimitive(ul, gamma);
  MhdState wr = ToPrimitive(ur, gamma);
  const int normal = IB1 + dir - 1;
  const Real bn =
      0.5 * (wl[normal] + wr[normal] - (right[IPS] - left[IPS]) / cleaning_speed);
  const Real psi =
      0.5 * (left[IPS] + right[IPS] - cleaning_speed * (wr[normal] - wl[normal]));
  // GLM bounds use the states before imposing the shared normal field.
  const auto [sl, sr] = mhd::WaveBounds(wl, wr, gamma, dir);
  wl[normal] = wr[normal] = bn;
  const MhdState ideal_flux = Solve(mhd::MakeRiemannFace(wl, wr, gamma, dir, sl, sr));
  GlmState flux;
  for (std::size_t n = 0; n < ideal_flux.size(); ++n)
    flux[n] = ideal_flux[n];
  flux[normal] = psi;
  flux[IPS] = cleaning_speed * cleaning_speed * bn;
  return flux;
}
} // namespace Hydro::glmmhd

#endif // RSOLVERS_GLMMHD_HPP_
