/// \file Initializes the 1D Brio–Wu MHD shock tube.

#include "brio_wu.hpp"

#include <numeric>

#include "application_input.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"

namespace brio_wu {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;

void ProblemGenerator(Mesh *mesh, ParameterInput *, MeshData<Real> *data) {
  const StateDescriptor &hydro = *mesh->packages.Get("Hydro");
  PARTHENON_REQUIRE_THROWS(mesh->ndim == 1, "Brio–Wu requires a 1D x1 mesh");
  const Hydro::Fluid fluid = hydro.Param<Hydro::Fluid>("fluid");
  PARTHENON_REQUIRE_THROWS(fluid != Hydro::Fluid::euler,
                           "Brio–Wu requires hydro/fluid=glmmhd or ctmhd");
  if (data->NumBlocks() == 0) return;

  const Real gamma = hydro.Param<Real>("AdiabaticIndex");
  const Real interface =
      std::midpoint(mesh->mesh_size.xmin(X1DIR), mesh->mesh_size.xmax(X1DIR));
  // Density, velocity, gas pressure, magnetic field, and cleaning scalar.
  const Hydro::GlmState left =
      Hydro::FromPrimitive(Hydro::GlmState{1, 0, 0, 0, 1, 0.75, 1, 0, 0}, gamma);
  const Hydro::GlmState right =
      Hydro::FromPrimitive(Hydro::GlmState{0.125, 0, 0, 0, 0.1, 0.75, -1, 0, 0}, gamma);

  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  using CellSpace =
      loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
  const bool ct = fluid == Hydro::Fluid::ctmhd;
  if (ct) {
    constexpr TopologicalElement face = TopologicalElement::F1;
    const auto magnetic = MakePackDescriptor(data, {"Bface"}).GetPack(data);
    const CellSpace faces(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                          magnetic.GetNBlocks(), data, face);
    loops::outer(
        faces, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
          loops::inner(
              range, [&](int k, int j, int i) { magnetic(b, face, 0, k, j, i) = 0.75; });
        });
  }
  const int components = ct ? static_cast<int>(Hydro::IPS) : Hydro::NMHD;
  const CellSpace cells(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, TopologicalElement::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        const auto &coords = cons.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          const Hydro::GlmState &state = coords.Xc<1>(i) < interface ? left : right;
          for (int n = 0; n < components; ++n) {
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
} // namespace brio_wu
