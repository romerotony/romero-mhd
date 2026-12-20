/// \file Starts Parthenon, selects a problem, and runs the Hydro driver.

#include <iostream>
#include <string>

#include "application_input.hpp"
#include "globals.hpp"
#include "hydro/hydro_driver.hpp"
#include "parameter_input.hpp"
#include "parthenon_manager.hpp"
#include "pgen/brio_wu.hpp"
#include "pgen/cpaw.hpp"
#include "pgen/orszag_tang.hpp"
#include "pgen/rt.hpp"
#include "pgen/sod.hpp"

int main(int argc, char *argv[]) {
  using parthenon::ParthenonManager;
  using parthenon::ParthenonStatus;
  ParthenonManager pman;

  // Initialize MPI/Kokkos and parse the command line and input deck.
  const ParthenonStatus status = pman.ParthenonInitEnv(argc, argv);
  if (status == ParthenonStatus::complete) {
    pman.ParthenonFinalize();
    return 0;
  }
  if (status == ParthenonStatus::error) {
    pman.ParthenonFinalize();
    return 1;
  }

  // Register application packages before Parthenon resolves fields and builds the mesh.
  parthenon::ParameterInput &input = *pman.pinput;
  const bool has_output_prefix = input.DoesParameterExist("parthenon/job", "problem_id");
  const std::string problem =
      input.DoesParameterExist("job", "problem_id")
          ? input.GetString("job", "problem_id")
          : (has_output_prefix ? input.GetString("parthenon/job", "problem_id") : "rt");
  if (problem == "rt") {
    rt::Configure(*pman.app_input);
  } else if (problem == "sod") {
    sod::Configure(*pman.app_input);
  } else if (problem == "brio_wu") {
    brio_wu::Configure(*pman.app_input);
  } else if (problem == "cpaw") {
    cpaw::Configure(*pman.app_input);
  } else if (problem == "orszag_tang") {
    orszag_tang::Configure(*pman.app_input);
  } else {
    if (parthenon::Globals::my_rank == 0) {
      std::cerr << "Unknown problem_id: " << problem << '\n';
    }
    pman.ParthenonFinalize();
    return 1;
  }
  pman.ParthenonInitPackagesAndMesh();

  Hydro::Evolve(*pman.pmesh, input, *pman.app_input);

  pman.ParthenonFinalize();
  return 0;
}
