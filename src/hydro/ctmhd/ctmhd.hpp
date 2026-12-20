/// \file Single-level constrained transport for Cartesian meshes.

#ifndef HYDRO_CTMHD_CTMHD_HPP_
#define HYDRO_CTMHD_CTMHD_HPP_

#include "basic_types.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "pack/sparse_pack/sparse_pack.hpp"

namespace parthenon {
template <typename T>
class MeshData;
class ParameterInput;
class StateDescriptor;
} // namespace parthenon

namespace Hydro::CTMHD {
using Data = parthenon::MeshData<parthenon::Real>;
using FaceSpace = parthenon::loop_abstraction::IndexSpace<
    parthenon::loop_abstraction::loop_tag::boiv,
    parthenon::loop_abstraction::inner_tag::logical_coords>;

/**
 * @brief Validate the CT mesh settings and register the staggered magnetic field.
 *
 * @param pkg Hydro package that owns the face field.
 * @param input Parsed mesh settings.
 */
void RegisterFaceField(parthenon::StateDescriptor &pkg, parthenon::ParameterInput &input);

/**
 * @brief Select the faces needed by CT's edge electric fields.
 *
 * @param data Mesh data on which to compute fluxes.
 * @param face Orientation of the faces.
 * @return Interior faces and their transverse halo in active dimensions.
 */
FaceSpace FluxFaces(Data *data, parthenon::TopologicalElement face);

/**
 * @brief Pack the staggered magnetic field for the Riemann solver.
 *
 * @param data Mesh data holding the face field.
 * @return Sparse pack of the face field.
 */
parthenon::SparsePack<> PackFaceField(Data *data);

/**
 * @brief Assemble the CT-contact electric field and advance the active faces.
 *
 * @param evaluation Stage containing fluid fluxes and the state used to compute them.
 * @param initial Beginning-of-step state.
 * @param output Destination for the new faces and their cell averages.
 * @param dt Time interval multiplying the curl.
 * @param rk_weight Weight of the evaluation state in the RK2 convex combination.
 */
void UpdateMagneticField(Data *evaluation, Data *initial, Data *output,
                         parthenon::Real dt, parthenon::Real rk_weight);

/**
 * @brief Measure the maximum absolute discrete face-field divergence.
 *
 * @param data Mesh data holding the face field.
 * @return Maximum absolute divergence over the local interior.
 */
parthenon::Real MaxDivergence(Data *data);
} // namespace Hydro::CTMHD

#endif // HYDRO_CTMHD_CTMHD_HPP_
