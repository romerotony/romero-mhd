/// \file Hydro source callback interface and constant x2 acceleration registration.

#ifndef HYDRO_SRCTERMS_CONSTANT_ACCEL_HPP_
#define HYDRO_SRCTERMS_CONSTANT_ACCEL_HPP_

#include "basic_types.hpp"

namespace parthenon {
template <typename T>
class MeshData;
class StateDescriptor;
} // namespace parthenon

namespace Hydro {

// Add dt times the source rate evaluated on a separate stage state.
using SourceUpdate = void (*)(parthenon::MeshData<parthenon::Real> *output,
                              parthenon::MeshData<parthenon::Real> *evaluation,
                              parthenon::Real dt);
inline constexpr char source_update_key[] = "source_update";

/**
 * @brief Store x2 acceleration and register the source callback if nonzero.
 *
 * @param pkg Hydro descriptor to receive the acceleration and callback.
 * @param accel Signed acceleration along x2 in simulation units.
 */
void RegisterConstantAcceleration(parthenon::StateDescriptor &pkg, parthenon::Real accel);

} // namespace Hydro

#endif // HYDRO_SRCTERMS_CONSTANT_ACCEL_HPP_
