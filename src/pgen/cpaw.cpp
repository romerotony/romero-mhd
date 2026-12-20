/// \file Periodic circularly polarized Alfvén waves.

// Based on the AthenaPK CPAW problem (PR #195), originally from Athena++.
// Copyright (c) 2014 James M. Stone and other code contributors.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "cpaw.hpp"

#include <cmath>
#include <numbers>

#include <Kokkos_Array.hpp>

#include "application_input.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"

namespace cpaw {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;
using Element = TopologicalElement;
using CellSpace =
    loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;

struct Wave {
  Real kx, ky, nx, ny, amplitude, potential_amplitude;

  KOKKOS_INLINE_FUNCTION Real Phase(Real x, Real y) const { return kx * x + ky * y; }

  KOKKOS_INLINE_FUNCTION Real Potential(Real x, Real y) const {
    return potential_amplitude * Kokkos::cos(Phase(x, y));
  }

  template <Element face, class Coordinates>
  KOKKOS_INLINE_FUNCTION Real FaceField(const Coordinates &coords, int, int j,
                                        int i) const {
    const Real x = coords.template Xf<1>(i);
    const Real y = coords.template Xf<2>(j);
    if constexpr (face == Element::F1) {
      return nx + (Potential(x, coords.template Xf<2>(j + 1)) - Potential(x, y)) /
                      coords.template Dxc<2>(j);
    } else {
      return ny - (Potential(coords.template Xf<1>(i + 1), y) - Potential(x, y)) /
                      coords.template Dxc<1>(i);
    }
  }
};

using Vector = Kokkos::Array<Real, 3>;

struct Wave3D {
  Vector wavevector, normal, sine, cosine;
  Real potential_amplitude;

  KOKKOS_INLINE_FUNCTION Real Potential(int component, const Vector &x) const {
    const Real phase = wavevector[0] * x[0] + wavevector[1] * x[1] + wavevector[2] * x[2];
    return potential_amplitude * (sine[component] * Kokkos::sin(phase) +
                                  cosine[component] * Kokkos::cos(phase));
  }

  KOKKOS_INLINE_FUNCTION Real Derivative(int component, int axis, Vector x,
                                         const Vector &dx, bool staggered) const {
    if (staggered) {
      // x is the lower corner of the face; sample the potential at edge centers.
      x[component] += 0.5 * dx[component];
      const Real low = Potential(component, x);
      x[axis] += dx[axis];
      return (Potential(component, x) - low) / dx[axis];
    }
    x[axis] -= dx[axis];
    const Real low = Potential(component, x);
    x[axis] += 2 * dx[axis];
    return (Potential(component, x) - low) / (2 * dx[axis]);
  }

  KOKKOS_INLINE_FUNCTION Real Field(int axis, const Vector &x, const Vector &dx,
                                    bool staggered) const {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    return normal[axis] +
           (Derivative(v, u, x, dx, staggered) - Derivative(u, v, x, dx, staggered));
  }

  template <Element face, class Coordinates>
  KOKKOS_INLINE_FUNCTION Real FaceField(const Coordinates &c, int k, int j, int i) const {
    constexpr int axis = face == Element::F1 ? 0 : face == Element::F2 ? 1 : 2;
    return Field(axis, {c.template Xf<1>(i), c.template Xf<2>(j), c.template Xf<3>(k)},
                 {c.template Dxc<1>(i), c.template Dxc<2>(j), c.template Dxc<3>(k)},
                 true);
  }
};

template <Element face, class Pack, class InitialWave>
void InitializeFaces(MeshData<Real> *data, const Pack &field, const InitialWave &wave) {
  const CellSpace faces(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        field.GetNBlocks(), data, face);
  loops::outer(
      faces, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = field.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          field(b, face, 0, k, j, i) = wave.template FaceField<face>(coords, k, j, i);
        });
      });
}

void ProblemGenerator(Mesh *mesh, ParameterInput *pin, MeshData<Real> *data) {
  const StateDescriptor &hydro = *mesh->packages.Get("Hydro");
  const Hydro::Fluid fluid = hydro.Param<Hydro::Fluid>("fluid");
  PARTHENON_REQUIRE_THROWS(fluid != Hydro::Fluid::euler, "CPAW requires an MHD mesh");
  constexpr char block[] = "parthenon/mesh";
  PARTHENON_REQUIRE_THROWS(pin->GetString(block, "ix1_bc") == "periodic" &&
                               pin->GetString(block, "ox1_bc") == "periodic",
                           "CPAW requires periodic x1 boundaries");
  if (data->NumBlocks() == 0) return;

  const bool ct = fluid == Hydro::Fluid::ctmhd;
  const bool two_d = mesh->ndim == 2;
  const bool three_d = mesh->ndim == 3;
  if (mesh->ndim >= 2) {
    PARTHENON_REQUIRE_THROWS(pin->GetString(block, "ix2_bc") == "periodic" &&
                                 pin->GetString(block, "ox2_bc") == "periodic",
                             "Multidimensional CPAW requires periodic x2 boundaries");
  }
  if (three_d) {
    PARTHENON_REQUIRE_THROWS(pin->GetString(block, "ix3_bc") == "periodic" &&
                                 pin->GetString(block, "ox3_bc") == "periodic",
                             "3D CPAW requires periodic x3 boundaries");
  }
  const RegionSize &region = mesh->mesh_size;
  constexpr Real two_pi = 2 * std::numbers::pi_v<Real>;
  const Real kx = two_pi / (region.xmax(X1DIR) - region.xmin(X1DIR));
  const Real ky =
      mesh->ndim >= 2 ? two_pi / (region.xmax(X2DIR) - region.xmin(X2DIR)) : 0;
  const Real kz = three_d ? two_pi / (region.xmax(X3DIR) - region.xmin(X3DIR)) : 0;
  const Real wavenumber = std::sqrt(kx * kx + ky * ky);
  constexpr Real amplitude = 0.1;
  const Wave wave{
      kx, ky, kx / wavenumber, ky / wavenumber, amplitude, amplitude / wavenumber};
  const Real magnitude = std::sqrt(wavenumber * wavenumber + kz * kz);
  const Vector normal{kx / magnitude, ky / magnitude, kz / magnitude};
  const Vector sine{-wave.ny, wave.nx, 0};
  // The second polarization is normal cross sine. This helicity gives curl(A) = |k| A.
  const Vector cosine{-normal[2] * sine[1], normal[2] * sine[0],
                      normal[0] * sine[1] - normal[1] * sine[0]};
  const Wave3D wave3d{{kx, ky, kz}, normal, sine, cosine, amplitude / magnitude};
  const Real gamma = hydro.Param<Real>("AdiabaticIndex");
  if (ct) {
    const auto field = MakePackDescriptor(data, {"Bface"}).GetPack(data);
    if (three_d) {
      InitializeFaces<Element::F1>(data, field, wave3d);
      InitializeFaces<Element::F2>(data, field, wave3d);
      InitializeFaces<Element::F3>(data, field, wave3d);
    } else {
      InitializeFaces<Element::F1>(data, field, wave);
      if (two_d) InitializeFaces<Element::F2>(data, field, wave);
    }
  }

  const int components = ct ? static_cast<int>(Hydro::IPS) : Hydro::NMHD;
  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  const CellSpace cells(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, Element::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = cons.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          if (three_d) {
            Vector bfield;
            if (ct) {
              bfield = {0.5 * (wave3d.FaceField<Element::F1>(coords, k, j, i) +
                               wave3d.FaceField<Element::F1>(coords, k, j, i + 1)),
                        0.5 * (wave3d.FaceField<Element::F2>(coords, k, j, i) +
                               wave3d.FaceField<Element::F2>(coords, k, j + 1, i)),
                        0.5 * (wave3d.FaceField<Element::F3>(coords, k, j, i) +
                               wave3d.FaceField<Element::F3>(coords, k + 1, j, i))};
            } else {
              const Vector x{coords.Xc<1>(i), coords.Xc<2>(j), coords.Xc<3>(k)};
              const Vector dx{coords.Dxc<1>(i), coords.Dxc<2>(j), coords.Dxc<3>(k)};
              for (int axis = 0; axis < 3; ++axis)
                bfield[axis] = wave3d.Field(axis, x, dx, false);
            }
            const Hydro::GlmState primitive{1,
                                            normal[0] - bfield[0],
                                            normal[1] - bfield[1],
                                            normal[2] - bfield[2],
                                            0.1,
                                            bfield[0],
                                            bfield[1],
                                            bfield[2],
                                            0};
            const Hydro::GlmState state = Hydro::FromPrimitive(primitive, gamma);
            for (int n = 0; n < components; ++n)
              cons(b, n, k, j, i) = state[n];
            return;
          }
          const Real x = coords.Xc<1>(i), y = coords.Xc<2>(j);
          const Real phase = wave.Phase(x, y);
          Real bx = wave.nx;
          Real by = wave.amplitude * Kokkos::sin(phase);
          if (two_d && ct) {
            bx = 0.5 * (wave.FaceField<Element::F1>(coords, k, j, i) +
                        wave.FaceField<Element::F1>(coords, k, j, i + 1));
            by = 0.5 * (wave.FaceField<Element::F2>(coords, k, j, i) +
                        wave.FaceField<Element::F2>(coords, k, j + 1, i));
          } else if (two_d) {
            // The centered curl cancels under GLM's cell-centered divergence.
            bx = wave.nx + (wave.Potential(x, coords.Xc<2>(j + 1)) -
                            wave.Potential(x, coords.Xc<2>(j - 1))) /
                               (2 * coords.Dxc<2>(j));
            by = wave.ny - (wave.Potential(coords.Xc<1>(i + 1), y) -
                            wave.Potential(coords.Xc<1>(i - 1), y)) /
                               (2 * coords.Dxc<1>(i));
          }
          const Real bz = wave.amplitude * Kokkos::cos(phase);
          const Hydro::GlmState primitive{1,  wave.nx - bx, wave.ny - by, -bz, 0.1,
                                          bx, by,           bz,           0};
          const Hydro::GlmState state = Hydro::FromPrimitive(primitive, gamma);
          for (int n = 0; n < components; ++n)
            cons(b, n, k, j, i) = state[n];
        });
      });
}
} // namespace

void Configure(parthenon::ApplicationInput &app) {
  app.ProcessPackages = Hydro::ProcessPackages;
  app.MeshProblemGenerator = ProblemGenerator;
}
} // namespace cpaw
