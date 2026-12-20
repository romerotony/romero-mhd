/// \file Initializes the periodic 2D Orszag–Tang vortex.

// Adapted from AthenaPK's Orszag–Tang problem generator.
// Copyright (c) 2021-2023, Athena Parthenon Collaboration. All rights reserved.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "orszag_tang.hpp"

#include <cmath>
#include <numbers>
#include <numeric>

#include "application_input.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"

namespace orszag_tang {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;
using Element = TopologicalElement;
using CellSpace =
    loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;

struct Vortex {
  Real kx, ky, xmid, ymid, b0;

  KOKKOS_INLINE_FUNCTION Real PhaseX(Real x) const { return kx * (x - xmid); }
  KOKKOS_INLINE_FUNCTION Real PhaseY(Real y) const { return ky * (y - ymid); }
};

template <Element face, class Pack>
void InitializeFaces(MeshData<Real> *data, const Pack &field, const Vortex &vortex) {
  const CellSpace faces(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        field.GetNBlocks(), data, face);
  loops::outer(
      faces, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = field.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          // Each normal component varies only in the transverse coordinate.
          const Real phase = face == Element::F1
                                 ? vortex.PhaseY(coords.template Xc<2>(j))
                                 : 2 * vortex.PhaseX(coords.template Xc<1>(i));
          field(b, face, 0, k, j, i) = vortex.b0 * Kokkos::sin(phase);
        });
      });
}

void ProblemGenerator(Mesh *mesh, ParameterInput *pin, MeshData<Real> *data) {
  const StateDescriptor &hydro = *mesh->packages.Get("Hydro");
  const Hydro::Fluid fluid = hydro.Param<Hydro::Fluid>("fluid");
  PARTHENON_REQUIRE_THROWS(mesh->ndim == 2 && fluid != Hydro::Fluid::euler,
                           "Orszag–Tang requires a 2D MHD mesh");
  constexpr char block[] = "parthenon/mesh";
  PARTHENON_REQUIRE_THROWS(pin->GetString(block, "ix1_bc") == "periodic" &&
                               pin->GetString(block, "ox1_bc") == "periodic" &&
                               pin->GetString(block, "ix2_bc") == "periodic" &&
                               pin->GetString(block, "ox2_bc") == "periodic",
                           "Orszag–Tang requires periodic boundaries");
  if (data->NumBlocks() == 0) return;

  const RegionSize &region = mesh->mesh_size;
  const Real xmin = region.xmin(X1DIR), xmax = region.xmax(X1DIR);
  const Real ymin = region.xmin(X2DIR), ymax = region.xmax(X2DIR);
  constexpr Real pi = std::numbers::pi_v<Real>;
  constexpr Real density = 25 / (36 * pi);
  constexpr Real pressure = 5 / (12 * pi);
  const Vortex vortex{2 * pi / (xmax - xmin), 2 * pi / (ymax - ymin),
                      std::midpoint(xmin, xmax), std::midpoint(ymin, ymax),
                      1 / std::sqrt(4 * pi)};
  const Real gamma = hydro.Param<Real>("AdiabaticIndex");
  const bool ct = fluid == Hydro::Fluid::ctmhd;
  if (ct) {
    const auto field = MakePackDescriptor(data, {"Bface"}).GetPack(data);
    InitializeFaces<Element::F1>(data, field, vortex);
    InitializeFaces<Element::F2>(data, field, vortex);
  }

  const int components = ct ? static_cast<int>(Hydro::IPS) : Hydro::NMHD;
  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  const CellSpace cells(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, Element::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = cons.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          const Real x = vortex.PhaseX(coords.Xc<1>(i));
          const Real y = vortex.PhaseY(coords.Xc<2>(j));
          // Use AthenaPK's sign convention on the centered unit box.
          const Real vx = Kokkos::sin(y);
          const Real vy = -Kokkos::sin(x);
          const Real bx = vortex.b0 * vx, by = vortex.b0 * Kokkos::sin(2 * x);
          const Hydro::GlmState primitive{density, vx, vy, 0, pressure, bx, by, 0, 0};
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
} // namespace orszag_tang
