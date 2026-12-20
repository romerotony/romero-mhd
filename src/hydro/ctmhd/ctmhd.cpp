/// \file CT-contact edge electric fields and magnetic curl updates.

// Adapted from AthenaPK's constrained-transport implementation (PR #195).
// Copyright (c) 2020-2021, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "ctmhd.hpp"

#include "eos/adiabatic_hydro.hpp"
#include "interface/metadata.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"

namespace Hydro::CTMHD {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;
using Element = TopologicalElement;
using CellSpace = FaceSpace;

CellSpace Interior(Data *data, Element element) {
  return CellSpace(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                   data->NumBlocks(), data, element);
}

KOKKOS_INLINE_FUNCTION Real Upwind(Real mass_flux, Real left, Real right) {
  if (mass_flux > 0) return left;
  if (mass_flux < 0) return right;
  return 0.5 * (left + right);
}

template <int axis, class Pack>
void AssembleElectricField(Data *data, const Pack &magnetic) {
  constexpr int u = (axis + 1) % 3, v = (axis + 2) % 3;
  constexpr Element faces[]{Element::F1, Element::F2, Element::F3};
  constexpr Element face_u = faces[u], face_v = faces[v];
  constexpr Element edges_by_axis[]{Element::E1, Element::E2, Element::E3};
  constexpr Element edge = edges_by_axis[axis];
  const auto cons =
      MakePackDescriptor(data, {"cons"}, {}, {PDOpt::WithFluxes}).GetPack(data);
  const CellSpace edges = Interior(data, edge);
  loops::outer(
      edges, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          const auto flux = [&](Element face, int n, int du, int dv) {
            return cons.flux(b, face, n, k + (u == 2) * du + (v == 2) * dv,
                             j + (u == 1) * du + (v == 1) * dv,
                             i + (u == 0) * du + (v == 0) * dv);
          };
          const auto electric = [&](int du, int dv) {
            const int kk = k + (u == 2) * du + (v == 2) * dv;
            const int jj = j + (u == 1) * du + (v == 1) * dv;
            const int ii = i + (u == 0) * du + (v == 0) * dv;
            return (cons(b, IM1 + v, kk, jj, ii) * cons(b, IB1 + u, kk, jj, ii) -
                    cons(b, IM1 + u, kk, jj, ii) * cons(b, IB1 + v, kk, jj, ii)) /
                   cons(b, IDN, kk, jj, ii);
          };
          const Real eu_lo = -flux(face_u, IB1 + v, 0, -1);
          const Real eu_hi = -flux(face_u, IB1 + v, 0, 0);
          const Real ev_lo = flux(face_v, IB1 + u, -1, 0);
          const Real ev_hi = flux(face_v, IB1 + u, 0, 0);
          const Real sw = electric(-1, -1), se = electric(0, -1);
          const Real nw = electric(-1, 0), ne = electric(0, 0);

          // Gardiner–Stone CT-contact: upwind each quarter-cell slope by mass flux.
          const Real bottom = Upwind(flux(face_u, IDN, 0, -1), ev_lo - sw, ev_hi - se);
          const Real top = Upwind(flux(face_u, IDN, 0, 0), ev_lo - nw, ev_hi - ne);
          const Real left = Upwind(flux(face_v, IDN, -1, 0), eu_lo - sw, eu_hi - nw);
          const Real right = Upwind(flux(face_v, IDN, 0, 0), eu_lo - se, eu_hi - ne);
          magnetic.flux(b, edge, 0, k, j, i) =
              0.25 * (eu_lo + eu_hi + ev_lo + ev_hi + bottom + top + left + right);
        });
      });
}

template <Element face, class Pack>
void UpdateFaces(Data *data, const Pack &stage, const Pack &old, const Pack &next,
                 Real dt, Real rk_weight, int ndim) {
  const CellSpace faces = Interior(data, face);
  loops::outer(
      faces, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = stage.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          Real field = (1 - rk_weight) * old(b, face, 0, k, j, i);
          if (rk_weight != 0) field += rk_weight * stage(b, face, 0, k, j, i);
          if constexpr (face != Element::F3) {
            if (ndim >= 2) {
              const Real edge = stage.flux(b, Element::E3, 0, k, j, i);
              if constexpr (face == Element::F1) {
                field += dt * (edge - stage.flux(b, Element::E3, 0, k, j + 1, i)) /
                         coords.template Dxc<2>(j);
              } else {
                field += dt * (stage.flux(b, Element::E3, 0, k, j, i + 1) - edge) /
                         coords.template Dxc<1>(i);
              }
            }
          }
          if (ndim == 3) {
            if constexpr (face != Element::F2) {
              const Real edge = stage.flux(b, Element::E2, 0, k, j, i);
              if constexpr (face == Element::F1) {
                field += dt * (stage.flux(b, Element::E2, 0, k + 1, j, i) - edge) /
                         coords.template Dxc<3>(k);
              } else {
                field += dt * (edge - stage.flux(b, Element::E2, 0, k, j, i + 1)) /
                         coords.template Dxc<1>(i);
              }
            }
            if constexpr (face != Element::F1) {
              const Real edge = stage.flux(b, Element::E1, 0, k, j, i);
              if constexpr (face == Element::F2) {
                field += dt * (edge - stage.flux(b, Element::E1, 0, k + 1, j, i)) /
                         coords.template Dxc<3>(k);
              } else {
                field += dt * (stage.flux(b, Element::E1, 0, k, j + 1, i) - edge) /
                         coords.template Dxc<2>(j);
              }
            }
          }
          next(b, face, 0, k, j, i) = field;
        });
      });
}
} // namespace

void RegisterFaceField(StateDescriptor &pkg, ParameterInput &input) {
  constexpr char mesh[] = "parthenon/mesh";
  PARTHENON_REQUIRE_THROWS(input.GetOrAddString(mesh, "refinement", "none") == "none",
                           "CT requires a single-level mesh");
  if (input.GetOrAddInteger(mesh, "nx2", 1) > 1) {
    PARTHENON_REQUIRE_THROWS(
        input.GetString(mesh, "ix1_bc") == "periodic" &&
            input.GetString(mesh, "ox1_bc") == "periodic" &&
            input.GetString(mesh, "ix2_bc") == "periodic" &&
            input.GetString(mesh, "ox2_bc") == "periodic",
        "Multidimensional CT requires periodic x1 and x2 boundaries");
  }
  if (input.GetOrAddInteger(mesh, "nx3", 1) > 1) {
    PARTHENON_REQUIRE_THROWS(input.GetString(mesh, "ix3_bc") == "periodic" &&
                                 input.GetString(mesh, "ox3_bc") == "periodic",
                             "3D CT requires periodic x3 boundaries");
  }
  pkg.AddField("Bface",
               Metadata({Metadata::Face, Metadata::Conserved, Metadata::Independent,
                         Metadata::WithFluxes, Metadata::FillGhost}));
}

FaceSpace FluxFaces(Data *data, Element face) {
  const int ndim = data->GetMeshPointer()->ndim;
  if (ndim == 1) return Interior(data, face);

  // Edge electric fields need fluxes on both sides of each transverse block boundary.
  constexpr IndexDomain interior = IndexDomain::interior;
  IndexRange ib = data->GetBoundsI(interior, face);
  IndexRange jb = data->GetBoundsJ(interior, face);
  IndexRange kb = data->GetBoundsK(interior, face);
  if (face != Element::F1) ib = {ib.s - 1, ib.e + 1};
  if (face != Element::F2) jb = {jb.s - 1, jb.e + 1};
  if (face != Element::F3 && ndim == 3) kb = {kb.s - 1, kb.e + 1};
  return FaceSpace(data->NumBlocks(), kb, jb, ib, data);
}

parthenon::SparsePack<> PackFaceField(Data *data) {
  return MakePackDescriptor(data, {"Bface"}).GetPack(data);
}

void UpdateMagneticField(Data *evaluation, Data *initial, Data *output, Real dt,
                         Real rk_weight) {
  const int ndim = evaluation->GetMeshPointer()->ndim;
  const auto stage = MakePackDescriptor(evaluation, {"Bface"}, {}, {PDOpt::WithFluxes})
                         .GetPack(evaluation);
  const auto old = PackFaceField(initial);
  const auto next = PackFaceField(output);
  if (ndim >= 2) AssembleElectricField<2>(evaluation, stage);
  if (ndim == 3) {
    AssembleElectricField<0>(evaluation, stage);
    AssembleElectricField<1>(evaluation, stage);
  }
  UpdateFaces<Element::F1>(output, stage, old, next, dt, rk_weight, ndim);
  if (ndim >= 2) UpdateFaces<Element::F2>(output, stage, old, next, dt, rk_weight, ndim);
  if (ndim == 3) UpdateFaces<Element::F3>(output, stage, old, next, dt, rk_weight, ndim);

  // The finite-volume solver uses cell averages of the evolved face components.
  const auto cons = MakePackDescriptor(output, {"cons"}).GetPack(output);
  const CellSpace cells = Interior(output, Element::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          cons(b, IB1, k, j, i) = 0.5 * (next(b, Element::F1, 0, k, j, i) +
                                         next(b, Element::F1, 0, k, j, i + 1));
          if (ndim >= 2) {
            cons(b, IB2, k, j, i) = 0.5 * (next(b, Element::F2, 0, k, j, i) +
                                           next(b, Element::F2, 0, k, j + 1, i));
          }
          if (ndim == 3) {
            cons(b, IB3, k, j, i) = 0.5 * (next(b, Element::F3, 0, k, j, i) +
                                           next(b, Element::F3, 0, k + 1, j, i));
          }
        });
      });
}

Real MaxDivergence(Data *data) {
  if (data->NumBlocks() == 0) return 0;
  const int ndim = data->GetMeshPointer()->ndim;
  const auto field = PackFaceField(data);
  const auto cells = Interior(data, Element::CC).WithReducer<Kokkos::Max<Real>>();
  using Range = decltype(cells)::idx_range_t;
  return loops::outer_reduce(
      cells, KOKKOS_LAMBDA(const Range &range, int b) {
        const auto &coords = field.GetCoordinates(b);
        loops::inner_reduce(range, [&](auto idx, Real &maximum) {
          const auto [k, j, i] = range.GetKJI(idx);
          Real div = (field(b, Element::F1, 0, k, j, i + 1) -
                      field(b, Element::F1, 0, k, j, i)) /
                     coords.Dxc<1>(i);
          if (ndim >= 2) {
            div += (field(b, Element::F2, 0, k, j + 1, i) -
                    field(b, Element::F2, 0, k, j, i)) /
                   coords.Dxc<2>(j);
          }
          if (ndim == 3) {
            div += (field(b, Element::F3, 0, k + 1, j, i) -
                    field(b, Element::F3, 0, k, j, i)) /
                   coords.Dxc<3>(k);
          }
          maximum = Kokkos::max(maximum, Kokkos::abs(div));
        });
      });
}
} // namespace Hydro::CTMHD
