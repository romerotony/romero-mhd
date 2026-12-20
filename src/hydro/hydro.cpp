/// \file Hydro package registration, CFL estimation, face fluxes, and conservative
/// updates.

#include "hydro.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "ctmhd/ctmhd.hpp"
#include "eos/adiabatic_hydro.hpp"
#include "interface/metadata.hpp"
#include "interface/state_descriptor.hpp"
#include "loop_abstraction/loop_abstraction.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "parameter_input.hpp"
#include "recon/recon.hpp"
#include "rsolvers/rsolvers.hpp"

namespace Hydro {
namespace {
using namespace parthenon;
namespace loops = parthenon::loop_abstraction;
using CellSpace =
    loops::IndexSpace<loops::loop_tag::boiv, loops::inner_tag::logical_coords>;
using Data = MeshData<Real>;

auto PackConservedWithFluxes(Data *data) {
  return MakePackDescriptor(data, {"cons"}, {}, {PDOpt::WithFluxes}).GetPack(data);
}

CellSpace Interior(Data *data, int blocks, TopologicalElement element) {
  return {loops::chunk_shape::ij_slab, IndexDomain::interior, 0, blocks, data, element};
}

template <class State = ConservedState, class Pack>
KOKKOS_INLINE_FUNCTION State Load(const Pack &cons, int b, int k, int j, int i) {
  State state{};
  for (std::size_t n = 0; n < state.size(); ++n)
    state[n] = cons(b, n, k, j, i);
  return state;
}

template <class State>
void FillPrimitiveOutput(Mesh *mesh, ParameterInput *, const SimTime &) {
  const Real gamma = mesh->packages.Get("Hydro")->Param<Real>("AdiabaticIndex");
  for (const auto &partition : mesh->GetDefaultBlockPartitions()) {
    Data *data = mesh->mesh_data.Add("base", partition).get();
    if (data->NumBlocks() == 0) continue;
    const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
    const auto prim = MakePackDescriptor(data, {"prim"}).GetPack(data);
    const CellSpace cells{
        loops::chunk_shape::ij_slab, IndexDomain::entire, 0, cons.GetNBlocks(), data,
        TopologicalElement::CC};
    loops::outer(
        cells, KOKKOS_LAMBDA(const loops::InnerIndexRange<CellSpace> &range, int b) {
          loops::inner(range, [&](int k, int j, int i) {
            const State w = ToPrimitive(Load<State>(cons, b, k, j, i), gamma);
            for (std::size_t n = 0; n < w.size(); ++n) {
              prim(b, n, k, j, i) = w[n];
            }
          });
        });
  }
  Kokkos::fence();
}

// Volume-integrated history diagnostics, following AthenaPK.
constexpr int kinetic_energy = NMHD;
constexpr int magnetic_energy = NMHD + 1;
constexpr int relative_divergence = NMHD + 2;
template <int component>
Real SumHistory(Data *data) {
  if (data->NumBlocks() == 0) return 0;
  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  const auto cells = Interior(data, cons.GetNBlocks(), TopologicalElement::CC)
                         .WithReducer<Kokkos::Sum<Real>>();
  using Range = decltype(cells)::idx_range_t;
  const Mesh *mesh = data->GetMeshPointer();
  const int ndim = mesh->ndim;
  const Real total = loops::outer_reduce(
      cells, KOKKOS_LAMBDA(const Range &range, int b) {
        loops::inner_reduce(range, [&](auto idx, Real &sum) {
          const auto [k, j, i] = range.GetKJI(idx);
          const auto &coords = cons.GetCoordinates(b);
          Real value;
          if constexpr (component == kinetic_energy) {
            const ConservedState u = Load(cons, b, k, j, i);
            value = (u[IM1] * u[IM1] + u[IM2] * u[IM2] + u[IM3] * u[IM3]) / (2 * u[IDN]);
          } else if constexpr (component == magnetic_energy ||
                               component == relative_divergence) {
            const Real energy = MagneticEnergy(
                cons(b, IB1, k, j, i), cons(b, IB2, k, j, i), cons(b, IB3, k, j, i));
            value = energy;
            if constexpr (component == relative_divergence) {
              if (energy == 0) return;
              const Real dx = coords.Dxc<1>(i), dy = coords.Dxc<2>(j),
                         dz = coords.Dxc<3>(k);
              Real div = (cons(b, IB1, k, j, i + 1) - cons(b, IB1, k, j, i - 1)) / dx;
              if (ndim >= 2) {
                div += (cons(b, IB2, k, j + 1, i) - cons(b, IB2, k, j - 1, i)) / dy;
              }
              if (ndim == 3) {
                div += (cons(b, IB3, k + 1, j, i) - cons(b, IB3, k - 1, j, i)) / dz;
              }
              // AthenaPK uses the cell diagonal to normalize the centered divergence.
              value = 0.5 * Kokkos::sqrt(dx * dx + dy * dy + dz * dz) * Kokkos::abs(div) /
                      Kokkos::sqrt(2 * energy);
            }
          } else {
            value = cons(b, component, k, j, i);
          }
          sum += value * coords.CellVolume(k, j, i);
        });
      });
  if constexpr (component == relative_divergence) {
    const RegionSize &region = mesh->mesh_size;
    Real volume = 1;
    for (int axis = 0; axis < 3; ++axis) {
      volume *= region.xmax_[axis] - region.xmin_[axis];
    }
    return total / volume;
  }
  return total;
}

template <int dir, RiemannSolver solver, Reconstruction method, class State, class Pack>
void CalculateDirectionalFluxes(Data *data, const Pack &cons, Real gamma,
                                Real cleaning_speed) {
  constexpr TopologicalElement face = dir == 1   ? TopologicalElement::F1
                                      : dir == 2 ? TopologicalElement::F2
                                                 : TopologicalElement::F3;
  constexpr bool ct = std::is_same_v<State, MhdState>;
  const CellSpace faces =
      ct ? CTMHD::FluxFaces(data, face) : Interior(data, cons.GetNBlocks(), face);
  // Non-CT kernels never access this pack.
  const auto magnetic = ct ? CTMHD::PackFaceField(data) : cons;

  loops::outer(
      faces, KOKKOS_LAMBDA(const loops::InnerIndexRange<CellSpace> &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          constexpr int dk = dir == 3, dj = dir == 2, di = dir == 1;
          recon::FaceStates states{Load<State>(cons, b, k - dk, j - dj, i - di),
                                   Load<State>(cons, b, k, j, i)};
          if constexpr (method == Reconstruction::plm) {
            states = recon::PLM(Load<State>(cons, b, k - 2 * dk, j - 2 * dj, i - 2 * di),
                                states.left, states.right,
                                Load<State>(cons, b, k + dk, j + dj, i + di), gamma);
          }

          State flux;
          if constexpr (ct) {
            const Real normal_field = magnetic(b, face, 0, k, j, i);
            flux = mhd::SolveHLLDWithNormalField(states.left, states.right, normal_field,
                                                 gamma, dir);
          } else if constexpr (solver == RiemannSolver::hlld) {
            flux = glmmhd::SolveGLM<mhd::SolveHLLD>(states.left, states.right, gamma, dir,
                                                    cleaning_speed);
          } else if constexpr (std::is_same_v<State, GlmState>) {
            flux = glmmhd::SolveGLM<mhd::SolveLLF>(states.left, states.right, gamma, dir,
                                                   cleaning_speed);
          } else {
            flux = Riemann<solver>::Solve(states.left, states.right, gamma, dir);
          }
          for (std::size_t n = 0; n < flux.size(); ++n) {
            cons.flux(b, face, n, k, j, i) = flux[n];
          }
        });
      });
}

template <RiemannSolver solver, Reconstruction method, class State, class Pack>
void CalculateActiveFluxes(Data *data, const Pack &cons, Real gamma,
                           Real cleaning_speed) {
  CalculateDirectionalFluxes<1, solver, method, State>(data, cons, gamma, cleaning_speed);
  const int ndim = data->GetMeshPointer()->ndim;
  if (ndim >= 2) {
    CalculateDirectionalFluxes<2, solver, method, State>(data, cons, gamma,
                                                         cleaning_speed);
  }
  if (ndim == 3) {
    CalculateDirectionalFluxes<3, solver, method, State>(data, cons, gamma,
                                                         cleaning_speed);
  }
}

//----------------------------------------------------------------------------------------
// Package setup

Real EstimateTimestep(Data *data);

std::shared_ptr<parthenon::StateDescriptor> Initialize(parthenon::ParameterInput *pin) {
  using parthenon::Metadata;
  const std::shared_ptr<StateDescriptor> pkg = std::make_shared<StateDescriptor>("Hydro");
  const parthenon::Real gamma = pin->GetReal("hydro", "gamma");
  PARTHENON_REQUIRE_THROWS(std::isfinite(gamma) && gamma > 1.0,
                           "hydro/gamma must be finite and greater than 1");
  pkg->AddParam("AdiabaticIndex", gamma);
  const std::string fluid_name = pin->GetOrAddString("hydro", "fluid", "euler");
  Fluid fluid = Fluid::euler;
  if (fluid_name == "glmmhd") {
    fluid = Fluid::glmmhd;
  } else if (fluid_name == "ctmhd") {
    fluid = Fluid::ctmhd;
  } else {
    PARTHENON_REQUIRE_THROWS(fluid_name == "euler",
                             "hydro/fluid must be euler, glmmhd, or ctmhd");
  }
  pkg->AddParam("fluid", fluid);
  const bool ct = fluid == Fluid::ctmhd;
  const bool glm = fluid == Fluid::glmmhd;

  // Select the Riemann solver and corrector reconstruction.
  const std::string riemann = pin->GetOrAddString("hydro", "riemann", "llf");
  const std::string reconstruction = pin->GetOrAddString("hydro", "reconstruction", "dc");
  const bool llf = riemann == "llf" || riemann == "rusanov";
  if (ct) {
    PARTHENON_REQUIRE_THROWS(riemann == "hlld" && reconstruction == "plm",
                             "CT requires HLLD and PLM");
  } else {
    PARTHENON_REQUIRE_THROWS(
        llf || (glm ? riemann == "hlld" : (riemann == "hllc" || riemann == "hlle")),
        glm ? "GLM-MHD requires hydro/riemann=hlld or llf (Rusanov)"
            : "Euler requires hydro/riemann=hllc, hlle, or llf (Rusanov)");
    PARTHENON_REQUIRE_THROWS(reconstruction == "dc" || reconstruction == "plm",
                             "hydro/reconstruction must be dc or plm");
    PARTHENON_REQUIRE_THROWS(!llf || reconstruction == "dc",
                             "LLF Riemann solver requires hydro/reconstruction=dc");
  }
  if (glm) {
    const Real alpha = pin->GetOrAddReal("hydro", "glmmhd_alpha", 0.1);
    PARTHENON_REQUIRE_THROWS(std::isfinite(alpha) && alpha >= 0,
                             "hydro/glmmhd_alpha must be finite and nonnegative");
    pkg->AddParam("glmmhd_alpha", alpha);
  }
  RiemannSolver solver = RiemannSolver::llf;
  if (riemann == "hlld") solver = RiemannSolver::hlld;
  if (riemann == "hllc") solver = RiemannSolver::hllc;
  if (riemann == "hlle") solver = RiemannSolver::hlle;
  pkg->AddParam("riemann", solver);
  pkg->AddParam("reconstruction",
                reconstruction == "plm" ? Reconstruction::plm : Reconstruction::dc);

  const std::string integrator =
      pin->GetOrAddString("parthenon/time", "integrator", "vl2");
  if (ct) {
    PARTHENON_REQUIRE_THROWS(integrator == "rk2",
                             "CT requires parthenon/time/integrator=rk2");
  } else if (glm) {
    PARTHENON_REQUIRE_THROWS(integrator == "vl2" || integrator == "rk2",
                             "GLM requires parthenon/time/integrator=vl2 or rk2");
  } else {
    PARTHENON_REQUIRE_THROWS(integrator == "vl2",
                             "Euler requires parthenon/time/integrator=vl2");
  }
  pkg->AddParam("cfl", pin->GetOrAddReal("parthenon/time", "cfl", 0.4));
  pkg->EstimateTimestepMesh = EstimateTimestep;

  // CT adds an evolved face field. The single-copy prim buffer is for output.
  std::vector<std::string> cons_labels{"density", "momentum_density_1",
                                       "momentum_density_2", "momentum_density_3",
                                       "total_energy_density"};
  std::vector<std::string> prim_labels{"density", "velocity_1", "velocity_2",
                                       "velocity_3", "pressure"};
  if (fluid != Fluid::euler) {
    const std::vector<std::string> magnetic_labels{"magnetic_field_1", "magnetic_field_2",
                                                   "magnetic_field_3"};
    cons_labels.insert(cons_labels.end(), magnetic_labels.begin(), magnetic_labels.end());
    prim_labels.insert(prim_labels.end(), magnetic_labels.begin(), magnetic_labels.end());
  }
  if (glm) {
    cons_labels.emplace_back("psi");
    prim_labels.emplace_back("psi");
  }
  if (ct) CTMHD::RegisterFaceField(*pkg, *pin);
  const int components = cons_labels.size();
  pkg->AddField("cons", Metadata({Metadata::Cell, Metadata::Independent,
                                  Metadata::FillGhost, Metadata::WithFluxes},
                                 {components}, cons_labels));
  pkg->AddField("prim", Metadata({Metadata::Cell, Metadata::Derived, Metadata::OneCopy},
                                 {components}, prim_labels));
  pkg->UserWorkBeforeOutputMesh = ct    ? FillPrimitiveOutput<MhdState>
                                  : glm ? FillPrimitiveOutput<GlmState>
                                        : FillPrimitiveOutput<ConservedState>;
  constexpr parthenon::UserHistoryOperation sum = parthenon::UserHistoryOperation::sum;
  parthenon::HstVar_list history{
      {sum, SumHistory<IDN>, "mass"},          {sum, SumHistory<IM1>, "1-mom"},
      {sum, SumHistory<IM2>, "2-mom"},         {sum, SumHistory<IM3>, "3-mom"},
      {sum, SumHistory<kinetic_energy>, "KE"}, {sum, SumHistory<IEN>, "tot-E"}};
  if (fluid != Fluid::euler) {
    history.emplace_back(sum, SumHistory<magnetic_energy>, "ME");
    if (ct) {
      history.emplace_back(parthenon::UserHistoryOperation::max, CTMHD::MaxDivergence,
                           "maxDivB");
    } else {
      history.emplace_back(sum, SumHistory<relative_divergence>, "relDivB");
    }
  }
  pkg->AddParam(parthenon::hist_param_key, history);
  return pkg;
}

Real EstimateTimestep(Data *data) {
  const Mesh *mesh = data->GetMeshPointer();
  const StateDescriptor &pkg = *mesh->packages.Get("Hydro");
  const Real gamma = pkg.Param<Real>("AdiabaticIndex");
  const bool mhd = pkg.Param<Fluid>("fluid") != Fluid::euler;
  const int ndim = mesh->ndim;
  const auto cons = MakePackDescriptor(data, {"cons"}).GetPack(data);
  const auto cells = Interior(data, cons.GetNBlocks(), TopologicalElement::CC)
                         .WithReducer<Kokkos::Min<Real>>();
  using Range = decltype(cells)::idx_range_t;

  const Real dt = loops::outer_reduce(
      cells, KOKKOS_LAMBDA(const Range &range, int b) {
        loops::inner_reduce(range, [&](auto idx, Real &minimum) {
          const auto [k, j, i] = range.GetKJI(idx);
          const auto &coords = cons.GetCoordinates(b);

          // Sum directional crossing rates for the multidimensional CFL limit.
          Real rate;
          if (mhd) {
            const MhdState w = ToPrimitive(Load<MhdState>(cons, b, k, j, i), gamma);
            if (!(w[IDN] > 0 && w[IEN] > 0)) {
              minimum = 0;
              return;
            }
            rate = mhd::SignalSpeed(w, gamma, 1) / coords.Dxc<1>(i);
            if (ndim >= 2) rate += mhd::SignalSpeed(w, gamma, 2) / coords.Dxc<2>(j);
            if (ndim == 3) rate += mhd::SignalSpeed(w, gamma, 3) / coords.Dxc<3>(k);
          } else {
            const riemann_detail::FaceState w =
                riemann_detail::Recover(Load(cons, b, k, j, i), gamma);
            rate = w.SignalSpeed(1) / coords.Dxc<1>(i);
            if (ndim >= 2) rate += w.SignalSpeed(2) / coords.Dxc<2>(j);
            if (ndim == 3) rate += w.SignalSpeed(3) / coords.Dxc<3>(k);
          }

          // Return a zero timestep rather than silently ignoring a NaN in the minimum.
          minimum = Kokkos::min(
              minimum, rate > 0 && Kokkos::isfinite(rate) ? Real(1) / rate : Real(0));
        });
      });
  return pkg.Param<Real>("cfl") * dt;
}
} // namespace

parthenon::Packages_t ProcessPackages(std::unique_ptr<parthenon::ParameterInput> &pin) {
  parthenon::Packages_t packages;
  packages.Add(Initialize(pin.get()));
  return packages;
}

//----------------------------------------------------------------------------------------
// Evolution kernels

void CalculateFluxes(Data *data, Reconstruction method, Real cleaning_speed) {
  const Mesh *mesh = data->GetMeshPointer();
  const StateDescriptor &pkg = *mesh->packages.Get("Hydro");
  const Real gamma = pkg.Param<Real>("AdiabaticIndex");
  const Fluid fluid = pkg.Param<Fluid>("fluid");
  const auto cons = PackConservedWithFluxes(data);

  // Dispatch once per partition, not once per face.
  if (fluid == Fluid::ctmhd) {
    CalculateActiveFluxes<RiemannSolver::hlld, Reconstruction::plm, MhdState>(data, cons,
                                                                              gamma, 0);
    return;
  }
  const auto dispatch = [&]<RiemannSolver solver, class State>() {
    if (method == Reconstruction::plm) {
      CalculateActiveFluxes<solver, Reconstruction::plm, State>(data, cons, gamma,
                                                                cleaning_speed);
    } else {
      CalculateActiveFluxes<solver, Reconstruction::dc, State>(data, cons, gamma,
                                                               cleaning_speed);
    }
  };
  const RiemannSolver solver = pkg.Param<RiemannSolver>("riemann");
  if (fluid == Fluid::glmmhd) {
    if (solver == RiemannSolver::hlld)
      dispatch.template operator()<RiemannSolver::hlld, GlmState>();
    else
      dispatch.template operator()<RiemannSolver::llf, GlmState>();
    return;
  }
  if (solver == RiemannSolver::hllc)
    dispatch.template operator()<RiemannSolver::hllc, ConservedState>();
  else if (solver == RiemannSolver::hlle)
    dispatch.template operator()<RiemannSolver::hlle, ConservedState>();
  else
    dispatch.template operator()<RiemannSolver::llf, ConservedState>();
}

void UpdateConserved(Data *flux_data, Data *initial, Data *output, Real dt,
                     Real psi_decay, Real rk_weight) {
  const Mesh *mesh = flux_data->GetMeshPointer();
  const int ndim = mesh->ndim;
  const StateDescriptor &pkg = *mesh->packages.Get("Hydro");
  const Fluid fluid = pkg.Param<Fluid>("fluid");
  const bool ct = fluid == Fluid::ctmhd;
  const bool glm = fluid == Fluid::glmmhd;
  const int components =
      ct ? static_cast<int>(IPS) : (glm ? static_cast<int>(NMHD) : NVAR);
  const auto cons = PackConservedWithFluxes(flux_data);
  const auto old = MakePackDescriptor(initial, {"cons"}).GetPack(initial);
  const auto next = MakePackDescriptor(output, {"cons"}).GetPack(output);
  const CellSpace cells = Interior(output, next.GetNBlocks(), TopologicalElement::CC);

  loops::outer(
      cells, KOKKOS_LAMBDA(const loops::InnerIndexRange<CellSpace> &range, int b) {
        loops::inner(range, [&](int k, int j, int i) {
          const auto &coords = cons.GetCoordinates(b);
          using Element = TopologicalElement;
          for (int n = 0; n < components; ++n) {
            if (ct && n >= IB1 && n < IB1 + ndim) continue;
            Real divergence = (cons.flux(b, Element::F1, n, k, j, i + 1) -
                               cons.flux(b, Element::F1, n, k, j, i)) /
                              coords.Dxc<1>(i);
            if (ndim >= 2) {
              divergence += (cons.flux(b, Element::F2, n, k, j + 1, i) -
                             cons.flux(b, Element::F2, n, k, j, i)) /
                            coords.Dxc<2>(j);
            }
            if (ndim == 3) {
              divergence += (cons.flux(b, Element::F3, n, k + 1, j, i) -
                             cons.flux(b, Element::F3, n, k, j, i)) /
                            coords.Dxc<3>(k);
            }
            Real state = old(b, n, k, j, i);
            if (rk_weight != 0) {
              // The RK2 predictor already includes GLM decay over the full step.
              if (glm && n == IPS) state *= psi_decay;
              state = (1 - rk_weight) * state + rk_weight * cons(b, n, k, j, i);
            }
            next(b, n, k, j, i) = state - dt * divergence;
          }
          if (glm && rk_weight == 0) next(b, IPS, k, j, i) *= psi_decay;
        });
      });
}
} // namespace Hydro
