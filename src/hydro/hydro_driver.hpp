/// \file Entry point for advancing a mesh with the Hydro driver.

#ifndef HYDRO_HYDRO_DRIVER_HPP_
#define HYDRO_HYDRO_DRIVER_HPP_

namespace parthenon {
class ApplicationInput;
class Mesh;
class ParameterInput;
} // namespace parthenon

namespace Hydro {
/**
 * @brief Advance the mesh with VL2 or RK2 and write scheduled outputs.
 *
 * @param mesh Initialized single-level mesh with valid conserved ghost cells.
 * @param input Time and output parameters.
 * @param app Application callbacks available to Parthenon outputs.
 */
void Evolve(parthenon::Mesh &mesh, parthenon::ParameterInput &input,
            parthenon::ApplicationInput &app);
} // namespace Hydro

#endif // HYDRO_HYDRO_DRIVER_HPP_
