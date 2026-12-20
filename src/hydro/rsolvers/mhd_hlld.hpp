/// \file HLLD flux for adiabatic ideal MHD.

// Adapted from AthenaPK's HLLD solver (Miyoshi & Kusano, JCP 208, 315, 2005).
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Copyright (c) 2014, James M. Stone and other Athena++ contributors.
// Licensed under the 3-Clause BSD License; see LICENSE.
#ifndef RSOLVERS_MHD_HLLD_HPP_
#define RSOLVERS_MHD_HLLD_HPP_

#include "mhd_llf.hpp"

namespace Hydro::mhd {
namespace hlld_detail {
/**
 * @brief Compute the scalar product of velocity and magnetic field.
 * @param u Conserved MHD state.
 * @return Velocity dotted with the magnetic field.
 */
KOKKOS_INLINE_FUNCTION Real VelocityDotField(const MhdState &u) {
  return (u[IM1] * u[IB1] + u[IM2] * u[IB2] + u[IM3] * u[IB3]) / u[IDN];
}

/**
 * @brief Compute the state between the fast and Alfvén waves on one side.
 * @param u Conserved state ahead of the fast wave.
 * @param w Primitive state ahead of the fast wave.
 * @param fast_speed Outer wave speed in the mesh frame.
 * @param contact_speed Contact discontinuity speed.
 * @param pressure Total pressure ahead of the fast wave.
 * @param star_pressure Common total pressure behind the fast waves.
 * @param dir One-based face normal.
 * @return Conserved star state.
 */
KOKKOS_INLINE_FUNCTION MhdState StarState(const MhdState &u, const MhdState &w,
                                          Real fast_speed, Real contact_speed,
                                          Real pressure, Real star_pressure, int dir) {
  const int axis = dir - 1;
  const Real vn = w[IM1 + axis], bn = w[IB1 + axis];
  const Real fast_relative = fast_speed - vn;
  const Real contact_relative = fast_speed - contact_speed;
  const Real mass_flux = u[IDN] * fast_relative;
  const Real bn2 = bn * bn;
  const Real denom = mass_flux * contact_relative - bn2;

  MhdState star = u;
  star[IDN] = mass_flux / contact_relative;
  star[IM1 + axis] = star[IDN] * contact_speed;
  for (int transverse = 1; transverse <= 2; ++transverse) {
    const int t = (axis + transverse) % 3;
    Real velocity = w[IM1 + t], field = w[IB1 + t];
    // At the coincident fast/Alfvén wave use the unchanged transverse state.
    if (Kokkos::abs(denom) > 1.e-8 * Kokkos::max(star_pressure, bn2)) {
      velocity -= field * bn * (contact_speed - vn) / denom;
      field *= (mass_flux * fast_relative - bn2) / denom;
    }
    star[IM1 + t] = star[IDN] * velocity;
    star[IB1 + t] = field;
  }
  star[IEN] = (fast_relative * u[IEN] - pressure * vn + star_pressure * contact_speed +
               bn * (VelocityDotField(u) - VelocityDotField(star))) /
              contact_relative;
  return star;
}

/**
 * @brief Add a wave's Rankine–Hugoniot flux jump.
 * @param flux Flux on the starting side; updated in place.
 * @param upstream Starting conserved state.
 * @param downstream Ending conserved state.
 * @param speed Wave speed in the mesh frame.
 */
KOKKOS_INLINE_FUNCTION void AddWave(MhdState &flux, const MhdState &upstream,
                                    const MhdState &downstream, Real speed) {
  for (std::size_t n = 0; n < flux.size(); ++n) {
    flux[n] += speed * (downstream[n] - upstream[n]);
  }
}
} // namespace hlld_detail

/**
 * @brief Compute the five-wave HLLD flux for the ideal-MHD part of the face problem.
 * @param face Left and right states with a shared face-normal magnetic field.
 * @return HLLD flux, or LLF if the intermediate wave fan is invalid.
 */
KOKKOS_INLINE_FUNCTION MhdState SolveHLLD(const RiemannFace &face) {
  using namespace hlld_detail;
  if (face.sl >= 0) return face.fl;
  if (face.sr <= 0) return face.fr;

  const int axis = face.dir - 1;
  const Real bn = face.wl[IB1 + axis];
  const Real vl = face.wl[IM1 + axis], vr = face.wr[IM1 + axis];
  const Real pl = face.wl[IEN] + MagneticEnergy(face.wl[IB1], face.wl[IB2], face.wl[IB3]);
  const Real pr = face.wr[IEN] + MagneticEnergy(face.wr[IB1], face.wr[IB2], face.wr[IB3]);
  const Real ml = face.ul[IDN] * (face.sl - vl), mr = face.ur[IDN] * (face.sr - vr);
  const Real sm = (mr * vr - ml * vl + pl - pr) / (mr - ml);
  const Real ps = 0.5 * ((pl + ml * (sm - vl)) + (pr + mr * (sm - vr)));
  if (!(face.sl < sm && sm < face.sr && ps > 0 && Kokkos::isfinite(ps))) {
    return SolveLLF(face);
  }
  const MhdState ul = StarState(face.ul, face.wl, face.sl, sm, pl, ps, face.dir);
  const MhdState ur = StarState(face.ur, face.wr, face.sr, sm, pr, ps, face.dir);
  if (!(ul[IDN] > 0 && ur[IDN] > 0 && Kokkos::isfinite(ul[IEN]) &&
        Kokkos::isfinite(ur[IEN]))) {
    return SolveLLF(face);
  }
  const Real sqrt_l = Kokkos::sqrt(ul[IDN]), sqrt_r = Kokkos::sqrt(ur[IDN]);
  const Real sl_alfven = sm - Kokkos::abs(bn) / sqrt_l;
  const Real sr_alfven = sm + Kokkos::abs(bn) / sqrt_r;

  const bool left = sm >= 0;
  const MhdState &side = left ? ul : ur;
  MhdState flux = left ? face.fl : face.fr;
  AddWave(flux, left ? face.ul : face.ur, side, left ? face.sl : face.sr);
  if (sl_alfven >= 0 || sr_alfven <= 0) return flux;

  // Across the Alfvén waves the transverse velocity and field become common.
  const Real sign_b = bn > 0 ? 1 : -1;
  const Real inv_sum = 1 / (sqrt_l + sqrt_r);
  MhdState middle = side;
  for (int transverse = 1; transverse <= 2; ++transverse) {
    const int t = (axis + transverse) % 3;
    const Real vlt = ul[IM1 + t] / ul[IDN], vrt = ur[IM1 + t] / ur[IDN];
    const Real bl = ul[IB1 + t], br = ur[IB1 + t];
    const Real velocity = (sqrt_l * vlt + sqrt_r * vrt + sign_b * (br - bl)) * inv_sum;
    const Real field =
        (sqrt_l * br + sqrt_r * bl + sign_b * sqrt_l * sqrt_r * (vrt - vlt)) * inv_sum;
    middle[IM1 + t] = middle[IDN] * velocity;
    middle[IB1 + t] = field;
  }
  const Real signed_root = left ? -sqrt_l : sqrt_r;
  middle[IEN] +=
      signed_root * sign_b * (VelocityDotField(side) - VelocityDotField(middle));
  if (!Kokkos::isfinite(middle[IEN])) return SolveLLF(face);
  AddWave(flux, side, middle, left ? sl_alfven : sr_alfven);
  return flux;
}

/**
 * @brief Impose a shared normal field before estimating wave speeds and solving HLLD.
 *
 * @param left Reconstructed conserved state on the lower-index side.
 * @param right Reconstructed conserved state on the higher-index side.
 * @param normal_field Prescribed face-normal magnetic field.
 * @param gamma Ideal-gas adiabatic index.
 * @param dir One-based face normal.
 * @return Numerical ideal-MHD flux.
 */
KOKKOS_INLINE_FUNCTION MhdState SolveHLLDWithNormalField(const MhdState &left,
                                                         const MhdState &right,
                                                         Real normal_field, Real gamma,
                                                         int dir) {
  MhdState wl = ToPrimitive(left, gamma);
  MhdState wr = ToPrimitive(right, gamma);
  wl[IB1 + dir - 1] = wr[IB1 + dir - 1] = normal_field;
  const auto [sl, sr] = WaveBounds(wl, wr, gamma, dir);
  return SolveHLLD(MakeRiemannFace(wl, wr, gamma, dir, sl, sr));
}
} // namespace Hydro::mhd

#endif // RSOLVERS_MHD_HLLD_HPP_
