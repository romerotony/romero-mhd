/// \file Registration for Hydro's pressure-projecting wall boundaries.

#ifndef BVALS_BOUNDARY_CONDITIONS_ROMERO_MHD_HPP_
#define BVALS_BOUNDARY_CONDITIONS_ROMERO_MHD_HPP_

namespace parthenon {
class ApplicationInput;
}

namespace Hydro {
/**
 * @brief Register pressure-projecting reflecting conditions on both x2 faces.
 *
 * @param app Parthenon application configuration to update before mesh creation.
 */
void RegisterPressureReflectingWalls(parthenon::ApplicationInput &app);
} // namespace Hydro

#endif // BVALS_BOUNDARY_CONDITIONS_ROMERO_MHD_HPP_
