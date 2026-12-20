/// \file Harmonic slope limiter for piecewise-linear reconstruction.

// Adapted from AthenaPK's piecewise-linear reconstruction.
// Copyright (c) 2020 James M. Stone and the Athena code team.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RECON_PLM_SIMPLE_HPP_
#define RECON_PLM_SIMPLE_HPP_

#include "basic_types.hpp"

namespace Hydro {
namespace recon {

/**
 * @brief Apply the harmonic slope limiter on a uniform grid.
 *
 * @param minus Sample in the preceding cell along the reconstruction axis.
 * @param center Sample in the cell being reconstructed.
 * @param plus Sample in the following cell along the reconstruction axis.
 * @return The limited change from the cell center to its right face.
 */
KOKKOS_INLINE_FUNCTION parthenon::Real
PLMHalfSlope(parthenon::Real minus, parthenon::Real center, parthenon::Real plus) {
  const parthenon::Real dl = center - minus;
  const parthenon::Real dr = plus - center;
  const parthenon::Real product = dl * dr;
  return product > 0 ? product / (dl + dr) : 0;
}

} // namespace recon
} // namespace Hydro

#endif // RECON_PLM_SIMPLE_HPP_
