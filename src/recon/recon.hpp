/// \file Reconstruction options and local conversion of cell averages to face states.

#ifndef RECON_RECON_HPP_
#define RECON_RECON_HPP_

#include "eos/adiabatic_hydro.hpp"
#include "plm_simple.hpp"

namespace Hydro {
enum class Reconstruction { dc, plm };

namespace recon {
using parthenon::Real;

/** Left and right conserved states at a common face. */
template <class State>
struct FaceStates {
  State left, right;
};

/**
 * @brief Reconstruct both sides of a face using limited primitive slopes.
 *
 * @param far_left Cell state one beyond `left` away from the face.
 * @param left Cell state immediately on the lower-index side of the face.
 * @param right Cell state immediately on the higher-index side of the face.
 * @param far_right Cell state one beyond `right` away from the face.
 * @param gamma Ideal-gas adiabatic index for both conversions.
 * @return Left and right reconstructed conserved states at the face.
 */
template <class State>
KOKKOS_INLINE_FUNCTION FaceStates<State> PLM(const State &far_left, const State &left,
                                             const State &right, const State &far_right,
                                             Real gamma) {
  const State wm = ToPrimitive(far_left, gamma);
  const State wl = ToPrimitive(left, gamma), wr = ToPrimitive(right, gamma);
  const State wp = ToPrimitive(far_right, gamma);
  State ql{}, qr{};
  for (std::size_t n = 0; n < ql.size(); ++n) {
    ql[n] = wl[n] + PLMHalfSlope(wm[n], wl[n], wr[n]);
    qr[n] = wr[n] - PLMHalfSlope(wl[n], wr[n], wp[n]);
  }
  return {FromPrimitive(ql, gamma), FromPrimitive(qr, gamma)};
}

} // namespace recon
} // namespace Hydro

#endif // RECON_RECON_HPP_
