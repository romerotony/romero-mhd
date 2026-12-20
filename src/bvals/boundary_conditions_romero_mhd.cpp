/// \file Reflects normal momentum and projects hydrostatic pressure into wall ghost
/// cells.

// Adapted from AthenaPK's ProjectPressureReflect boundary condition.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "boundary_conditions_romero_mhd.hpp"

#include "application_input.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/meshblock.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"

namespace Hydro {
namespace {
namespace loops = parthenon::loop_abstraction;
using namespace parthenon;

template <bool inner>
void ProjectPressureReflect(std::shared_ptr<MeshBlockData<Real>> &data, bool coarse) {
  const MeshBlock *block = data->GetBlockPointer();
  const StateDescriptor &hydro = *block->packages.Get("Hydro");
  const Real accel = hydro.Param<Real>("const_a");
  const Real gamma = hydro.Param<Real>("AdiabaticIndex");
  const bool glm = hydro.Param<Fluid>("fluid") == Fluid::glmmhd;
  const int components = glm ? static_cast<int>(NMHD) : NVAR;
  const auto &bounds = coarse ? block->c_cellbounds : block->cellbounds;
  const IndexRange jy = bounds.GetBoundsJ(IndexDomain::interior);
  const int mirror_offset = inner ? 2 * jy.s - 1 : 2 * jy.e + 1;
  constexpr IndexDomain domain = inner ? IndexDomain::inner_x2 : IndexDomain::outer_x2;
  const std::set<PDOpt> opts =
      coarse ? std::set<PDOpt>{PDOpt::Coarse} : std::set<PDOpt>{};
  const auto cons =
      MakePackDescriptor(data.get(), {"cons"}, {}, opts).GetPack(data.get());
  const Coordinates_t coords = coarse ? Coordinates_t(block->coords, 2) : block->coords;

  using CellSpace =
      loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
  const CellSpace ghosts(cons.GetNBlocks(), bounds.GetBoundsK(domain),
                         bounds.GetBoundsJ(domain), bounds.GetBoundsI(domain),
                         data.get());
  loops::outer(
      ghosts, KOKKOS_LAMBDA(const loops::InnerIndexRange<CellSpace> &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          const int mirror_j = mirror_offset - j;
          GlmState ghost{};
          for (int n = 0; n < components; ++n) {
            ghost[n] = cons(b, n, k, mirror_j, i);
          }
          ghost[IM2] *= -1;
          // The normal field is odd; tangential fields and psi are even.
          ghost[IB2] *= -1;

          const Real dy = coords.Xc<2>(j) - coords.Xc<2>(mirror_j);
          // Reflection preserves kinetic and magnetic energy.
          ghost[IEN] += ghost[IDN] * accel * dy / (gamma - 1.0);

          const Real pressure = GasPressure(ghost, gamma);
          PARTHENON_REQUIRE(
              Kokkos::isfinite(pressure) && pressure > 0,
              inner
                  ? "project_pressure_reflect: invalid pressure in inner x2 ghost cell"
                  : "project_pressure_reflect: invalid pressure in outer x2 ghost cell");
          for (int n = 0; n < components; ++n) {
            cons(b, n, k, j, i) = ghost[n];
          }
        });
      });
}
} // namespace

void RegisterPressureReflectingWalls(parthenon::ApplicationInput &app) {
  app.RegisterBoundaryCondition(parthenon::BoundaryFace::inner_x2,
                                "project_pressure_reflect", ProjectPressureReflect<true>);
  app.RegisterBoundaryCondition(parthenon::BoundaryFace::outer_x2,
                                "project_pressure_reflect",
                                ProjectPressureReflect<false>);
}
} // namespace Hydro
