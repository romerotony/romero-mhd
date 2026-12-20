"""Measure and plot convergence from the saved 3D CPAW final snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import seaborn as sns
from numpy.typing import NDArray

from phdf import load_slice, primitive_components


ROOT = Path(__file__).resolve().parents[1]
RESOLUTIONS = ((32, 24, 16), (64, 48, 32), (128, 96, 64))
DOMAIN = np.array([2.0, 1.5, 1.0])
PERIOD = 1.0 / np.linalg.norm(1.0 / DOMAIN)
MODES = ("glm", "ct")


def measure(path: Path, grid: tuple[int, int, int]) -> tuple[float, float]:
  """Compare cell-centered fields to exact cell averages and read native div B."""
  with h5py.File(path) as snapshot:
    info = snapshot["Info"].attrs
    time = float(info["Time"])
    bounds = np.asarray(info["RootGridDomain"]).reshape(3, 3)[:, :2]
    if (
      info["NumDims"] != 3 or info["IncludesGhost"]
      or tuple(info["RootGridSize"]) != grid
      or not np.array_equal(bounds[:, 0], np.zeros(3))
      or not np.array_equal(bounds[:, 1], DOMAIN)
      or not np.isclose(time, PERIOD, rtol=0, atol=1e-14)
    ):
      raise ValueError(f"{path}: expected a 3D CPAW snapshot at one period on grid {grid}")

    labels = primitive_components(info)
    magnetic = [labels.index(f"prim_magnetic_field_{d}") for d in (1, 2, 3)]
    prim = snapshot["prim"]
    nx, ny, nz = info["MeshBlockSize"]
    spacing = DOMAIN / grid
    wavevector = 2 * np.pi / DOMAIN
    wavenumber = np.linalg.norm(wavevector)
    normal = wavevector / wavenumber
    sine = np.array([-normal[1], normal[0], 0.0]) / np.linalg.norm(normal[:2])
    cosine = np.cross(normal, sine)
    # A single Fourier mode averages over each cell by one sinc factor per axis.
    amplitude = 0.1 * np.prod(np.sinc(spacing / DOMAIN))
    error_sum = 0.0
    for block, (i, j, k) in enumerate(snapshot["LogicalLocations"][:, :3]):
      x = (i * nx + np.arange(nx) + 0.5) * spacing[0]
      y = (j * ny + np.arange(ny) + 0.5) * spacing[1]
      z = (k * nz + np.arange(nz) + 0.5) * spacing[2]
      phase = (
        wavevector[0] * x[None, None, :] + wavevector[1] * y[None, :, None]
        + wavevector[2] * z[:, None, None] - wavenumber * time
      )
      exact = normal[:, None, None, None] + amplitude * (
        sine[:, None, None, None] * np.sin(phase) + cosine[:, None, None, None] * np.cos(phase)
      )
      error_sum += np.linalg.norm(prim[block, magnetic] - exact, axis=0).sum()
  return float(error_sum / np.prod(grid)), load_slice(path).peak_divb


def observed_orders(errors: NDArray[np.float64]) -> NDArray[np.float64]:
  return np.log2(errors[:-1] / errors[1:])


def plot(path: Path, data: dict[str, NDArray[np.float64]], *, divergence: bool = False) -> None:
  """Save one log-log comparison in the Sod study's style."""
  fig, ax = plt.subplots(figsize=(7.5, 4.6))
  fig.subplots_adjust(left=0.18, right=0.96, bottom=0.26, top=0.75)
  title = "Maximum Magnetic Divergence" if divergence else "Magnetic Field Convergence"
  fig.suptitle(f"3D Alfvén Wave - {title}", y=0.96)
  fig.text(0.5, 0.82, "One wave period · RK2 · HLLD · Harmonic PLM · CFL 0.4",
           ha="center")
  cells = np.array([grid[0] for grid in RESOLUTIONS])
  colors = sns.color_palette("colorblind", n_colors=len(MODES))
  for mode, color, marker, style in zip(MODES, colors, ("o", "s"), ("-", "--")):
    values = data[mode][:, int(divergence)]
    sns.lineplot(x=cells, y=values, ax=ax, color=color,
                 marker=marker, ls=style, label=f"{mode.upper()}-MHD", legend=False, lw=1.8)
    if not divergence:
      # Geometric means place the labels halfway along each log-log segment.
      above = mode == "glm"
      for i, order in enumerate(observed_orders(values)):
        ax.annotate(
          rf"$p = {order:.2f}$",
          (np.sqrt(cells[i] * cells[i + 1]), np.sqrt(values[i] * values[i + 1])),
          xytext=(0, 10 if above else -10), textcoords="offset points",
          ha="center", va="bottom" if above else "top", color=color, fontsize=10,
        )

  if divergence:
    ax.set_ylabel(r"$\max_{\mathrm{volume}}|\nabla\cdot\mathbf{B}|$")
  else:
    ax.set_ylabel(r"Magnetic field $L_1$ error")
  ax.set(xscale="log", yscale="log", xlabel="Grid resolution")
  ax.set_xticks(cells, [" × ".join(map(str, grid)) for grid in RESOLUTIONS])
  ax.xaxis.set_minor_locator(NullLocator())
  ax.set_xlim(cells[0] / 1.12, cells[-1] * 1.12)
  fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
             frameon=False, bbox_to_anchor=(0.5, 0.025))
  sns.despine(fig=fig)
  fig.savefig(path, dpi=250 if divergence else 300)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, default=ROOT / "test/cpaw-convergence")
  parser.add_argument("--error-only", action="store_true", help="Leave the divergence plot intact.")
  args = parser.parse_args()
  output = args.output_dir
  data: dict[str, NDArray[np.float64]] = {}
  print("| Method | Resolution | Magnetic field L1 error | Order | Max abs div B |")
  print("|---|---|---:|---:|---:|")
  for mode in MODES:
    data[mode] = np.array([
      measure(output / "runs" / f"{mode}-n{grid[0]}" / "parthenon.out2.final.phdf", grid)
      for grid in RESOLUTIONS
    ])
    orders = observed_orders(data[mode][:, 0])
    order_labels = ["—", *(f"{order:.2f}" for order in orders)]
    for grid, (error, divb), order in zip(RESOLUTIONS, data[mode], order_labels):
      resolution = "×".join(map(str, grid))
      print(f"| {mode.upper()} | {resolution} | {error:.4e} | {order} | {divb:.4e} |")

  sns.set_theme(style="darkgrid", rc={
    "font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 12,
    "axes.labelsize": 14, "axes.titlesize": 16, "figure.titlesize": 18,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
  })
  plot(output / "magnetic-field-error.png", data)
  if not args.error_only:
    plot(output / "magnetic-divergence.png", data, divergence=True)


if __name__ == "__main__":
  main()
