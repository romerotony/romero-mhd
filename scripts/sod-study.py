"""Plot the four Sod comparisons from saved simulation results."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess

import h5py
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MultipleLocator
import seaborn as sns
from numpy.typing import NDArray

from phdf import primitive_components


ROOT = Path(__file__).resolve().parents[1]
TIME = 0.2
GAMMA = 1.4
FloatArray = NDArray[np.float64]
Curve = tuple[str, FloatArray, FloatArray]
Zoom = tuple[str, tuple[float, float], tuple[float, float]]


def exact_sod(x: FloatArray) -> FloatArray:
  """Sample the standard Sod solution: left rarefaction, contact, right shock."""
  rho_l, p_l = 1.0, 1.0
  rho_r, p_r = 0.125, 0.1
  gm, gp = GAMMA - 1, GAMMA + 1
  c_l = np.sqrt(GAMMA * p_l / rho_l)
  c_r = np.sqrt(GAMMA * p_r / rho_r)
  exponent = gm / (2 * GAMMA)

  # Match the velocities behind the left rarefaction and right shock.
  low, high = p_r, p_l
  for _ in range(55):
    pressure = (low + high) / 2
    u_left = 2 * c_l / gm * (1 - (pressure / p_l)**exponent)
    u_right = (pressure - p_r) * np.sqrt(2 / (gp * rho_r * (pressure + gm / gp * p_r)))
    if u_right > u_left:
      high = pressure
    else:
      low = pressure
  p_star, u_star = pressure, (u_left + u_right) / 2
  c_star = c_l * (p_star / p_l)**exponent
  rho_star_l = rho_l * (p_star / p_l)**(1 / GAMMA)
  ratio = p_star / p_r
  rho_star_r = rho_r * (ratio + gm / gp) / (1 + gm / gp * ratio)
  shock = c_r * np.sqrt((gp * ratio + gm) / (2 * GAMMA))

  xi = (x - 0.5) / TIME
  state = np.broadcast_to([[rho_r], [0.0], [p_r]], (3, x.size)).copy()
  state[:, xi < shock] = np.array([[rho_star_r], [u_star], [p_star]])
  state[:, xi < u_star] = np.array([[rho_star_l], [u_star], [p_star]])
  inside_fan = (xi >= -c_l) & (xi < u_star - c_star)
  c = (2 * c_l - gm * xi[inside_fan]) / gp
  state[:, inside_fan] = [
    rho_l * (c / c_l)**(2 / gm),
    2 / gp * (c_l + xi[inside_fan]),
    p_l * (c / c_l)**(2 * GAMMA / gm),
  ]
  state[:, xi < -c_l] = np.array([[rho_l], [0.0], [p_l]])
  return state


def solution(
  binary: Path | None,
  output: Path,
  solver: str,
  reconstruction: str,
  cells: int,
  cfl: float,
) -> tuple[FloatArray, FloatArray, int, bool]:
  """Read the final primitive fields in spatial order."""
  directory = output / "runs" / f"{solver}-{reconstruction}-n{cells}-cfl{cfl:g}"
  final = directory / "parthenon.prim.final.phdf"
  log_path = directory / "run.log"
  if not final.exists():
    if binary is None:
      raise FileNotFoundError(f"Missing saved Sod result: {final}")
    directory.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
      subprocess.run(
        [
          binary, "-i", ROOT / "inputs/sod.in",
          f"hydro/riemann={solver}", f"hydro/reconstruction={reconstruction}",
          f"parthenon/mesh/nx1={cells}", f"parthenon/time/cfl={cfl}",
          f"parthenon/time/tlim={TIME}", "parthenon/time/integrator=vl2",
          "parthenon/time/ncycle_out=0", "parthenon/output0/dt=1",
        ],
        cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True,
      )

  with h5py.File(final) as snapshot:
    info = snapshot["Info"].attrs
    labels = primitive_components(info)
    fields = [labels.index(f"prim_{name}") for name in ("density", "velocity_1", "pressure")]
    blocks = np.argsort(snapshot["LogicalLocations"][:, 0])
    values = snapshot["prim"][:][blocks][:, fields, 0, 0, :]
    values = values.transpose(1, 0, 2).reshape(3, -1)
    if values.shape[1] != cells or not np.isclose(info["Time"], TIME):
      raise ValueError(f"Unexpected resolution or final time in {final}")
    if not np.isfinite(values).all() or np.min(values[[0, 2]]) <= 0:
      raise ValueError(f"Nonphysical primitive values in {final}")
    steps = int(info["NCycle"])
  x = (np.arange(cells) + 0.5) / cells
  completed = log_path.exists() and "Driver completed." in log_path.read_text().splitlines()
  return x, values, steps, completed


def plot_profiles(
  ax: Axes, index: int, curves: list[Curve], *, exact_width: float = 2,
) -> None:
  """Draw one primitive field with the common colors and line styles."""
  exact_x = np.linspace(0, 1, 6001)
  sns.lineplot(
    x=exact_x, y=exact_sod(exact_x)[index], ax=ax, estimator=None, errorbar=None,
    legend=False, color="0.15", lw=exact_width, label="Exact", zorder=2,
  )
  colors = sns.color_palette("colorblind", n_colors=len(curves))
  styles = ("-", "--", "-.")
  for (label, x, values), color, style in zip(curves, colors, styles):
    sns.lineplot(
      x=x, y=values[index], ax=ax, estimator=None, errorbar=None, legend=False,
      color=color, ls=style, lw=1.6, label=label, zorder=3,
    )


def plot_comparison(
  path: Path,
  title: str,
  settings: str,
  curves: list[Curve],
  *,
  contact_inset: bool = False,
  zooms: tuple[Zoom, ...] = (),
  rows: Sequence[tuple[str, ...]] = (),
) -> None:
  """Write the requested panel layout with the shared title and legend."""
  widths = (1.45, 1) if rows else (1, 1) if zooms else (1, 1, 1)
  fig, axes = plt.subplots(1, len(widths), figsize=(12, 4.4), width_ratios=widths)
  fig.subplots_adjust(
    left=0.075, right=0.975, bottom=0.23, top=0.74, wspace=0.18 if rows else 0.33,
  )
  fig.suptitle(f"Sod Shock Tube - {title}", y=0.96)
  fig.text(0.5, 0.83, rf"$t = {TIME:.2f}$ · VL2 · {settings}", ha="center")

  if zooms:
    for ax, (name, xlim, ylim) in zip(axes, zooms):
      plot_profiles(ax, 0, curves, exact_width=1.35)
      ax.set(title=name, xlabel=r"$x_1$", ylabel=r"$\rho$", xlim=xlim, ylim=ylim)
      ax.xaxis.set_major_locator(MultipleLocator(0.03))
  else:
    names = ("Density",) if rows else ("Density", "Velocity", "Pressure")
    for index, name in enumerate(names):
      ax = axes[index]
      plot_profiles(ax, index, curves, exact_width=1.35 if rows or contact_inset else 2)
      ax.set(title=name, xlabel=r"$x_1$", ylabel=(r"$\rho$", r"$u$", r"$p$")[index],
             xlim=(0, 1))
      ax.xaxis.set_major_locator(MultipleLocator(0.2))

  if contact_inset:
    density_ax = axes[0]
    inset = density_ax.inset_axes([0.45, 0.58, 0.44, 0.38])
    plot_profiles(inset, 0, curves, exact_width=1.35)
    inset.set(
      xlim=(0.60, 0.78), ylim=(0.24, 0.46),
      xticks=(0.60, 0.69, 0.78), yticks=(0.25, 0.35, 0.45),
    )
    inset.yaxis.tick_right()
    inset.tick_params(labelsize=9, length=2, pad=2)
    x_labels = inset.get_xticklabels()
    x_labels[0].set_ha("left")
    x_labels[-1].set_ha("right")
    for spine in inset.spines.values():
      spine.set_color("0.55")
      spine.set_linewidth(0.7)
    density_ax.indicate_inset((0.60, 0.24, 0.18, 0.22), edgecolor="0.45", alpha=0.65)

  if rows:
    table_ax = axes[1]
    table_ax.set_title("Run Summary")
    table_ax.set_axis_off()
    table = table_ax.table(
      cellText=rows, colLabels=("CFL", "Timesteps", r"Density $L_1$", "Completed"),
      cellLoc="center", colWidths=(0.16, 0.26, 0.30, 0.28), bbox=(0, 0.25, 1, 0.64),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, _), cell in table.get_celld().items():
      cell.set(facecolor="#D9DAE4" if row == 0 else mpl.rcParams["axes.facecolor"],
               edgecolor="white")
      if row == 0:
        cell.get_text().set_weight("bold")
    table_ax.text(0.5, 0.15, "Density error evaluated at cell centers",
                  transform=table_ax.transAxes, ha="center", fontsize=11)

  sns.despine(fig=fig)
  density_bounds = axes[0].get_position()
  legend_center = density_bounds.x0 + density_bounds.width / 2 if rows else 0.5
  fig.legend(
    *axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(curves) + 1,
    frameon=False, bbox_to_anchor=(legend_center, 0.025),
  )
  fig.savefig(path, dpi=250)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--binary", type=Path, help="Run missing cases with this executable.")
  parser.add_argument("--output-dir", type=Path, default=ROOT / "test/sod-study")
  args = parser.parse_args()
  output = args.output_dir.resolve()
  binary = args.binary.resolve() if args.binary else None
  baseline = ("hllc", "plm", 256, 0.4)
  hllc_dc = ("hllc", "dc", 256, 0.4)
  comparisons = [
    ("01-solvers", "Riemann Solvers", "Donor cell · 256 cells · CFL 0.4",
     [("Rusanov", ("rusanov", "dc", 256, 0.4)),
      ("HLLE", ("hlle", "dc", 256, 0.4)), ("HLLC", hllc_dc)]),
    ("02-reconstruction", "Reconstruction", "HLLC · 256 cells · CFL 0.4",
     [("Donor cell", hllc_dc), ("Harmonic PLM", baseline)]),
    ("03-resolution", "Spatial Resolution", "HLLC · Harmonic PLM · CFL 0.4",
     [(f"{n} cells", ("hllc", "plm", n, 0.4)) for n in (128, 256, 512)]),
    ("04-cfl", "CFL Sensitivity", "HLLC · Harmonic PLM · 256 cells",
     [(f"CFL {cfl:g}", ("hllc", "plm", 256, cfl)) for cfl in (0.2, 0.4, 0.8)]),
  ]
  data = {}
  sns.set_theme(style="darkgrid", rc={
    "font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 12,
    "axes.labelsize": 14, "axes.titlesize": 16, "figure.titlesize": 18,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
  })
  for filename, title, settings, cases in comparisons:
    curves = []
    rows = []
    for label, case in cases:
      if case not in data:
        data[case] = solution(binary, output, *case)
      x, values, steps, completed = data[case]
      curves.append((label, x, values))
      if filename == "04-cfl":
        error = np.mean(np.abs(values[0] - exact_sod(x)[0]))
        rows.append((f"{case[-1]:g}", str(steps), f"{error:.3e}",
                     "Yes" if completed else "Unverified"))
    zooms = (
      ("Density at the Contact", (0.63, 0.75), (0.24, 0.45)),
      ("Density at the Shock", (0.81, 0.90), (0.10, 0.29)),
    ) if filename == "03-resolution" else ()
    plot_comparison(
      output / f"{filename}.png", title, settings, curves,
      contact_inset=filename == "01-solvers", zooms=zooms, rows=rows,
    )


if __name__ == "__main__":
  main()
