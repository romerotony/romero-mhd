/// \file Configures and initializes the 2D Rayleigh–Taylor problem.

// Initial profiles adapted from AthenaPK's Rayleigh–Taylor problem generator.
// Copyright (c) 2021, Athena-Parthenon Collaboration. All rights reserved.
// Copyright (c) 2014, James M. Stone and other Athena++ contributors.
// Licensed under the 3-Clause BSD License; see LICENSE.
#include "rt.hpp"

// Standard library
#include <cmath>
#include <numbers>

#include "application_input.hpp"
#include "bvals/boundary_conditions_romero_mhd.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "hydro/hydro.hpp"
#include "hydro/srcterms/constant_accel.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"

namespace rt {
namespace {
namespace loops = parthenon::loop_abstraction;
using parthenon::Real;

struct InitialProfile {
  Real rho_ratio, amplitude, kx, ky, b0;
};

parthenon::Packages_t ProcessPackages(std::unique_ptr<parthenon::ParameterInput> &pin) {
  parthenon::Packages_t packages = Hydro::ProcessPackages(pin);
  parthenon::StateDescriptor &hydro = *packages.Get("Hydro");
  const Hydro::Fluid fluid = hydro.Param<Hydro::Fluid>("fluid");
  PARTHENON_REQUIRE_THROWS(fluid != Hydro::Fluid::ctmhd,
                           "Rayleigh–Taylor does not support CT wall boundaries");
  constexpr char mesh[] = "parthenon/mesh";
  constexpr char problem[] = "problem/rt";
  PARTHENON_REQUIRE_THROWS(pin->GetInteger(mesh, "nx1") > 1 &&
                               pin->GetInteger(mesh, "nx2") > 1 &&
                               pin->GetOrAddInteger(mesh, "nx3", 1) == 1,
                           "Rayleigh–Taylor initialization requires a 2D x1–x2 mesh");

  // Use one perturbation wavelength per domain length.
  const Real xmin = pin->GetReal(mesh, "x1min"), xmax = pin->GetReal(mesh, "x1max");
  const Real ymin = pin->GetReal(mesh, "x2min"), ymax = pin->GetReal(mesh, "x2max");
  const Real lx = xmax - xmin, ly = ymax - ymin;
  constexpr Real two_pi = 2 * std::numbers::pi_v<Real>;
  const Real accel = pin->GetReal(problem, "const_a");
  const Real b0 = fluid == Hydro::Fluid::glmmhd ? pin->GetReal(problem, "b0") : 0.0;
  PARTHENON_REQUIRE_THROWS(std::isfinite(Hydro::MagneticEnergy(b0, 0, 0)),
                           "Rayleigh–Taylor magnetic energy must be finite");
  const InitialProfile profile{pin->GetOrAddReal(problem, "rho_ratio", 2.0),
                               pin->GetReal(problem, "perturb_amp"), two_pi / lx,
                               two_pi / ly, b0};
  PARTHENON_REQUIRE_THROWS(std::isfinite(profile.rho_ratio) && profile.rho_ratio > 0,
                           "Rayleigh–Taylor density ratio must be finite and positive");

  // The initial pressure is continuous at x2=0 and monotone.
  const Real p0 = 1.0 / hydro.Param<Real>("AdiabaticIndex");
  const auto pressure = [&](Real y) {
    return p0 + accel * (y > 0 ? profile.rho_ratio : 1.0) * y;
  };
  const Real p_lower = pressure(ymin), p_upper = pressure(ymax);
  PARTHENON_REQUIRE_THROWS(
      std::isfinite(p_lower) && p_lower > 0 && std::isfinite(p_upper) && p_upper > 0,
      "Rayleigh–Taylor pressure must be finite and positive at both vertical boundaries");

  hydro.AddParam("rt_initial_profile", profile);
  Hydro::RegisterConstantAcceleration(hydro, accel);
  return packages;
}

//----------------------------------------------------------------------------------------

void ProblemGenerator(parthenon::Mesh *mesh, parthenon::ParameterInput *,
                      parthenon::MeshData<Real> *data) {
  if (data->NumBlocks() == 0) return;

  const parthenon::StateDescriptor &hydro = *mesh->packages.Get("Hydro");
  const InitialProfile profile = hydro.Param<InitialProfile>("rt_initial_profile");
  const Real gamma = hydro.Param<Real>("AdiabaticIndex");
  const Real accel = hydro.Param<Real>("const_a");
  const Real p0 = 1.0 / gamma;
  const bool mhd = hydro.Param<Hydro::Fluid>("fluid") == Hydro::Fluid::glmmhd;

  // Initialize the interior; Parthenon fills the ghosts afterward.
  const auto cons = parthenon::MakePackDescriptor(data, {"cons"}).GetPack(data);
  using CellSpace =
      loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
  const CellSpace cells(loops::chunk_shape::ij_slab, parthenon::IndexDomain::interior, 0,
                        cons.GetNBlocks(), data, parthenon::TopologicalElement::CC);

  loops::outer(
      cells, KOKKOS_LAMBDA(const loops::InnerIndexRange<CellSpace> &range, int b) {
        const auto &coords = cons.GetCoordinates(b);
        loops::inner(range, [&](int k, int j, int i) {
          const Real x = coords.Xc<1>(i), y = coords.Xc<2>(j);
          const Real density = y > 0.0 ? profile.rho_ratio : 1.0;
          const Real pressure = p0 + accel * density * y;

          // Seed the interface with a vertical velocity perturbation.
          const Real vy = 0.25 * profile.amplitude * (1.0 + Kokkos::cos(profile.kx * x)) *
                          (1.0 + Kokkos::cos(profile.ky * y));

          const Hydro::ConservedState state =
              Hydro::MakeConservedState(gamma, density, pressure, 0.0, vy, 0.0);
          for (int n = 0; n < Hydro::NVAR; ++n) {
            cons(b, n, k, j, i) = state[n];
          }
          if (mhd) {
            cons(b, Hydro::IB1, k, j, i) = profile.b0;
            cons(b, Hydro::IB2, k, j, i) = 0;
            cons(b, Hydro::IB3, k, j, i) = 0;
            cons(b, Hydro::IEN, k, j, i) += Hydro::MagneticEnergy(profile.b0, 0, 0);
          }
        });
      });
}
} // namespace

void Configure(parthenon::ApplicationInput &app) {
  app.ProcessPackages = ProcessPackages;
  app.MeshProblemGenerator = ProblemGenerator;
  Hydro::RegisterPressureReflectingWalls(app);
}
} // namespace rt
