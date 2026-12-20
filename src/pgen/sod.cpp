/// \file Initializes the Sod shock tube along x1.

// Adapted from AthenaPK's Sod problem generator.
// Copyright (c) 2020-2021, Athena Parthenon Collaboration. All rights reserved.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "sod.hpp"

#include <cmath>

#include "application_input.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"

namespace sod {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;

void ProblemGenerator(Mesh *mesh, ParameterInput *input, MeshData<Real> *data) {
  const StateDescriptor &hydro = *mesh->packages.Get("Hydro");
  PARTHENON_REQUIRE_THROWS(hydro.Param<Hydro::Fluid>("fluid") == Hydro::Fluid::euler,
                           "Sod requires hydro/fluid=euler");
  if (data->NumBlocks() == 0) return;

  constexpr char block[] = "problem/sod";
  const Real rho_l = input->GetOrAddReal(block, "rho_l", 1.0);
  const Real pres_l = input->GetOrAddReal(block, "pres_l", 1.0);
  const Real u_l = input->GetOrAddReal(block, "u_l", 0.0);
  const Real rho_r = input->GetOrAddReal(block, "rho_r", 0.125);
  const Real pres_r = input->GetOrAddReal(block, "pres_r", 0.1);
  const Real u_r = input->GetOrAddReal(block, "u_r", 0.0);
  const Real interface = input->GetOrAddReal(block, "x_discont", 0.5);
  PARTHENON_REQUIRE_THROWS(std::isfinite(interface), "Sod x_discont must be finite");
  const Hydro::ConservedState left =
      Hydro::MakeConservedState(hydro, rho_l, pres_l, u_l, 0, 0);
  const Hydro::ConservedState right =
      Hydro::MakeConservedState(hydro, rho_r, pres_r, u_r, 0, 0);

  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  using CellSpace =
      loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
  const CellSpace cells(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, TopologicalElement::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = cons.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          const Hydro::ConservedState &state = coords.Xc<1>(i) < interface ? left : right;
          for (int n = 0; n < Hydro::NVAR; ++n) {
            cons(b, n, k, j, i) = state[n];
          }
        });
      });
}
} // namespace

void Configure(parthenon::ApplicationInput &app) {
  app.ProcessPackages = Hydro::ProcessPackages;
  app.MeshProblemGenerator = ProblemGenerator;
}
} // namespace sod
