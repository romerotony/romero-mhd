/// \file Hydro package interface and finite-volume stage kernels.

#ifndef HYDRO_HYDRO_HPP_
#define HYDRO_HYDRO_HPP_

#include <memory>

#include "basic_types.hpp"
#include "interface/packages.hpp"

namespace parthenon {
template <typename T>
class MeshData;
class ParameterInput;
} // namespace parthenon

namespace Hydro {

enum class Fluid { euler, glmmhd, ctmhd };
enum class Reconstruction;

/**
 * @brief Assemble the application packages before mesh creation.
 *
 * @param pin Parsed input deck used to configure the packages.
 * @return The package collection containing Hydro.
 */
parthenon::Packages_t ProcessPackages(std::unique_ptr<parthenon::ParameterInput> &pin);

/**
 * @brief Reconstruct face states and compute fluxes in every active direction.
 *
 * @param data Stage partition with valid conserved ghost cells; receives face fluxes.
 * @param method Reconstruction to use for this stage.
 * @param cleaning_speed GLM wave speed; unused for Euler and CT.
 */
void CalculateFluxes(parthenon::MeshData<parthenon::Real> *data, Reconstruction method,
                     parthenon::Real cleaning_speed);
/**
 * @brief Update the initial state by subtracting the time-integrated flux divergence.
 *
 * @param flux_data Stage partition containing the computed face fluxes.
 * @param initial Partition holding the conserved state at the start of the step.
 * @param output Destination partition for the updated interior; may alias `initial`.
 * @param dt Stage update interval in simulation time units.
 * @param psi_decay Dedner damping factor for this stage.
 * @param rk_weight Weight of the evaluation state in the RK2 combination.
 */
void UpdateConserved(parthenon::MeshData<parthenon::Real> *flux_data,
                     parthenon::MeshData<parthenon::Real> *initial,
                     parthenon::MeshData<parthenon::Real> *output, parthenon::Real dt,
                     parthenon::Real psi_decay, parthenon::Real rk_weight);

} // namespace Hydro

#endif // HYDRO_HYDRO_HPP_
