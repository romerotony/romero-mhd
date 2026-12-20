/// \file VL2 and RK2 stage scheduling, timestep selection, and boundary exchange.

#include "hydro_driver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include <Kokkos_Timer.hpp>

#include "basic_types.hpp"
#include "bvals/comms/bvals_in_one.hpp"
#include "ctmhd/ctmhd.hpp"
#include "globals.hpp"
#include "hydro.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "recon/recon.hpp"
#include "srcterms/constant_accel.hpp"

namespace Hydro {
namespace {
using namespace parthenon;

using Stage = std::vector<std::shared_ptr<MeshData<Real>>>;

void OutputCycleDiagnostics(const SimTime &tm) {
  if (Globals::my_rank == 0 && tm.ncycle_out != 0 && tm.ncycle % tm.ncycle_out == 0) {
    constexpr int precision = std::numeric_limits<Real>::max_digits10 - 1;
    std::printf("cycle=%d time=%.*e dt=%.*e\n", tm.ncycle, precision, tm.time, precision,
                tm.dt);
    std::fflush(stdout);
  }
}

// Match Parthenon's evolution summary.
void OutputCompletion(Mesh &mesh, const SimTime &tm, double walltime) {
  OutputCycleDiagnostics(tm);
  if (Globals::my_rank != 0) return;

  const double zone_cycles = static_cast<double>(mesh.GetTotalCells()) * tm.ncycle;
  const double rate = walltime > 0 ? zone_cycles / walltime : 0;
  std::printf("\nDriver completed.\ntime=%.16g cycle=%d\ntlim=%.16g nlim=%d\n"
              "\nwalltime used = %.6g\nzone-cycles/wallsecond = %.6g\n",
              tm.time, tm.ncycle, tm.tlim, tm.nlim, walltime, rate);
  std::fflush(stdout);
}

// Evaluate fluxes at the stage state and combine with the start of the step.
void AdvanceStage(Mesh &mesh, const Stage &evaluation, const Stage &initial,
                  Stage &output, Reconstruction reconstruction, Real dt,
                  SourceUpdate source, Real cleaning_speed, Real psi_decay,
                  Real rk_weight = 0) {
  if (output.empty()) return;

  const bool ct = mesh.packages.Get("Hydro")->Param<Fluid>("fluid") == Fluid::ctmhd;
  TaskCollection tasks;
  TaskRegion &update = tasks.AddRegion(output.size());
  for (std::size_t p = 0; p < output.size(); ++p) {
    MeshData<Real> *sample = evaluation[p].get();
    MeshData<Real> *old = initial[p].get();
    MeshData<Real> *next = output[p].get();
    TaskList &list = update[p];

    const TaskID fluxes =
        list.AddTask(TaskID(0), [sample, reconstruction, cleaning_speed] {
          CalculateFluxes(sample, reconstruction, cleaning_speed);
          return TaskStatus::complete;
        });
    const TaskID conserved =
        list.AddTask(fluxes, [sample, old, next, dt, psi_decay, ct, rk_weight] {
          UpdateConserved(sample, old, next, dt, psi_decay, rk_weight);
          if (ct) CTMHD::UpdateMagneticField(sample, old, next, dt, rk_weight);
          return TaskStatus::complete;
        });

    if (source) {
      list.AddTask(conserved, [next, sample, dt, source] {
        source(next, sample, dt);
        return TaskStatus::complete;
      });
    }
  }

  // Finish every partition's update before exchanging the new stage state.
  TaskRegion &sync = tasks.AddRegion(1);
  sync[0].AddTask(TaskID(0), [] {
    Kokkos::fence();
    return TaskStatus::complete;
  });

  TaskRegion &exchange = tasks.AddRegion(output.size());
  for (std::size_t p = 0; p < output.size(); ++p) {
    AddBoundaryExchangeTasks(TaskID(0), exchange[p], output[p], false);
  }

  if (tasks.Execute(mesh.task_collection_timeout_in_seconds) !=
      TaskListStatus::complete) {
    PARTHENON_THROW("Hydro stage tasks did not complete");
  }
}
} // namespace

//----------------------------------------------------------------------------------------

void Evolve(parthenon::Mesh &mesh, parthenon::ParameterInput &input,
            parthenon::ApplicationInput &app) {
  using namespace parthenon;
  const Real start_time = input.GetOrAddReal("parthenon/time", "start_time", 0);
  const Real tlim = input.GetReal("parthenon/time", "tlim");
  const int ncycle_out = input.GetOrAddInteger(
      "parthenon/time", "ncycle_out", 1, "interval in cycles for stdout diagnostics");
  PARTHENON_REQUIRE_THROWS(std::isfinite(start_time) && std::isfinite(tlim),
                           "Simulation times must be finite");
  SimTime tm(start_time, tlim, -1, 0, ncycle_out, 0, 0);
  StateDescriptor &pkg = *mesh.packages.Get("Hydro");
  const Fluid fluid = pkg.Param<Fluid>("fluid");
  const bool rk2 = input.GetString("parthenon/time", "integrator") == "rk2";
  Outputs outputs(&mesh, &input, &app, &tm);
  outputs.MakeOutputs(&mesh, &input, &tm);
  const Kokkos::Timer timer;
  if (!tm.KeepGoing()) {
    OutputCompletion(mesh, tm, timer.seconds());
    return;
  }

  PARTHENON_REQUIRE_THROWS(!mesh.multilevel && Globals::nghost >= 1,
                           "Evolution requires a single-level mesh with ghosts");
  const Reconstruction reconstruction = pkg.Param<Reconstruction>("reconstruction");
  PARTHENON_REQUIRE_THROWS(reconstruction != Reconstruction::plm || Globals::nghost >= 2,
                           "PLM reconstruction needs at least two ghost cells");
  const SourceUpdate source = pkg.AllParams().hasKey(source_update_key)
                                  ? pkg.Param<SourceUpdate>(source_update_key)
                                  : nullptr;
  const Real cfl = pkg.Param<Real>("cfl");
  PARTHENON_REQUIRE_THROWS(cfl > 0 && cfl <= 1, "CFL must be in (0, 1]");
  const bool glm = fluid == Fluid::glmmhd;
  const Real alpha = glm ? pkg.Param<Real>("glmmhd_alpha") : 0;
  Real min_dx = std::numeric_limits<Real>::max(), sum_inv_dx = 0;
  if (glm) {
    const RegionSize &region = mesh.mesh_size;
    for (int axis = 0; axis < mesh.ndim; ++axis) {
      const Real dx = (region.xmax_[axis] - region.xmin_[axis]) / region.nx_[axis];
      min_dx = std::min(min_dx, dx);
      sum_inv_dx += 1 / dx;
    }
  }

  // Keep the start-of-step and predictor states in separate stage containers.
  Stage base, stage;
  for (const auto &partition : mesh.GetDefaultBlockPartitions()) {
    std::shared_ptr<MeshData<Real>> &data = mesh.mesh_data.Add("base", partition);
    if (data->NumBlocks() == 0) continue;
    base.push_back(data);
    stage.push_back(mesh.mesh_data.Add(rk2 ? "rk2_stage" : "vl2_half", data));
  }

  while (tm.KeepGoing()) {
    // Take the smallest CFL limit across partitions and ranks.
    Real dt = std::numeric_limits<Real>::max();
    for (const std::shared_ptr<MeshData<Real>> &data : base) {
      dt = std::min(dt, pkg.EstimateTimestep(data.get()));
    }
#ifdef MPI_PARALLEL
    PARTHENON_MPI_CHECK(
        MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_PARTHENON_REAL, MPI_MIN, MPI_COMM_WORLD));
#endif
    PARTHENON_REQUIRE_THROWS(std::isfinite(dt) && dt > 0 &&
                                 dt < std::numeric_limits<Real>::max(),
                             "CFL timestep is invalid; check the conserved state");

    Real cleaning_speed = 0, decay_rate = 0;
    if (glm) {
      // Use the unclipped physical CFL step to set one speed for both stages.
      cleaning_speed = cfl * min_dx / dt;
      dt = std::min(dt, cfl / (cleaning_speed * sum_inv_dx));
      decay_rate = alpha * (cleaning_speed / min_dx);
    }
    const Real remaining = tlim - tm.time;
    tm.dt = std::min(dt, remaining);
    PARTHENON_REQUIRE_THROWS(tm.time + tm.dt > tm.time,
                             "Timestep cannot advance simulation time");
    OutputCycleDiagnostics(tm);

    if (rk2) {
      const Real decay = std::exp(-decay_rate * tm.dt);
      AdvanceStage(mesh, base, base, stage, reconstruction, tm.dt, source, cleaning_speed,
                   decay);
      AdvanceStage(mesh, stage, base, base, reconstruction, tm.dt / 2, source,
                   cleaning_speed, decay, 0.5);
    } else {
      // Predict with constant face states, then correct from the midpoint.
      const Real half_decay = std::exp(-decay_rate * (tm.dt / 2));
      AdvanceStage(mesh, base, base, stage, Reconstruction::dc, tm.dt / 2, source,
                   cleaning_speed, half_decay);
      AdvanceStage(mesh, stage, base, base, reconstruction, tm.dt, source, cleaning_speed,
                   half_decay * half_decay);
    }
    tm.time = tm.dt == remaining ? tlim : tm.time + tm.dt;
    ++tm.ncycle;
    const SignalHandler::OutputSignal signal = tm.KeepGoing()
                                                   ? SignalHandler::OutputSignal::none
                                                   : SignalHandler::OutputSignal::final;
    outputs.MakeOutputs(&mesh, &input, &tm, signal);
  }
  OutputCompletion(mesh, tm, timer.seconds());
}
} // namespace Hydro
