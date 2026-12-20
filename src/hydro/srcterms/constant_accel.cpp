/// \file Applies the x2 gravity source to momentum and total energy at a VL2 stage.

#include "constant_accel.hpp"

#include "eos/adiabatic_hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"

namespace Hydro {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;

void ApplyConstantAcceleration(MeshData<Real> *data, MeshData<Real> *evaluation,
                               Real dt) {
  const StateDescriptor &pkg = *data->GetMeshPointer()->packages.Get("Hydro");
  const Real dv = pkg.Param<Real>("const_a") * dt;
  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  const auto state = MakePackDescriptor(evaluation, {"cons"}).GetPack(evaluation);

  using CellSpace =
      loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
  const CellSpace cells(loops::chunk_shape::ij_slab, IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, TopologicalElement::CC);
  loops::outer(
      cells, KOKKOS_LAMBDA(const CellSpace::idx_range_t &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          // Use stage momentum for gravity's work.
          cons(b, IEN, k, j, i) += state(b, IM2, k, j, i) * dv;
          cons(b, IM2, k, j, i) += state(b, IDN, k, j, i) * dv;
        });
      });
}
} // namespace

void RegisterConstantAcceleration(parthenon::StateDescriptor &pkg,
                                  parthenon::Real accel) {
  pkg.AddParam("const_a", accel);
  if (accel != 0)
    pkg.AddParam<SourceUpdate>(source_update_key, ApplyConstantAcceleration);
}

} // namespace Hydro
