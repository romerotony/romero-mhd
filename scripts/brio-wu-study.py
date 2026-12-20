"""Plot the saved Brio–Wu solver and spatial-resolution comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
import seaborn as sns
from numpy.typing import NDArray

from phdf import primitive_components


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("density", "pressure", "velocity_1", "magnetic_field_2")
TITLES = ("Density", "Pressure", "Normal Velocity", "Transverse Magnetic Field")
SYMBOLS = (r"$\rho$", r"$p$", r"$v_x$", r"$B_y$")
Profile = tuple[NDArray[np.float64], NDArray[np.float64]]
Curve = tuple[str, Profile, tuple[float, float, float], str]
Zoom = tuple[tuple[float, float], tuple[float, float]]


def profile(directory: Path, solver: str, reconstruction: str, cells: int) -> Profile:
  path = directory / "runs" / f"{solver}-{reconstruction}-n{cells}" / "parthenon.out2.final.phdf"
  with h5py.File(path) as snapshot:
    info = snapshot["Info"].attrs
    labels = primitive_components(info)
    indices = [labels.index(f"prim_{field}") for field in FIELDS]
    blocks = np.argsort(snapshot["LogicalLocations"][:, 0])
    values = snapshot["prim"][:][blocks][:, indices, 0, 0, :]
    values = values.transpose(1, 0, 2).reshape(len(FIELDS), -1)
    left, right = info["RootGridDomain"][:2]
    if values.shape[1] != cells or not np.isclose(info["Time"], 0.1):
      raise ValueError(f"{path}: unexpected resolution or final time")
    if not np.isfinite(values).all() or np.min(values[:2]) <= 0:
      raise ValueError(f"{path}: nonphysical primitive values")
  return left + (np.arange(cells) + 0.5) * (right - left) / cells, values


def plot(
  path: Path,
  title: str,
  setup: str,
  reference: Profile,
  curves: list[Curve],
  panels: tuple[int, ...],
  *,
  zooms: tuple[Zoom, ...] = (),
) -> None:
  """Use the same legend and line styling across both slide figures."""
  rows = 2 if len(panels) == 4 else 1
  fig, axes = plt.subplots(rows, 2, figsize=(11.2, 6.3 if rows == 2 else 4.6))
  fig.subplots_adjust(
    left=0.09, right=0.97, bottom=0.17 if rows == 2 else 0.24,
    top=0.75 if rows == 2 else 0.70, wspace=0.26, hspace=0.55,
  )
  fig.suptitle(f"Brio–Wu Shock Tube - {title}", y=0.96)
  fig.text(
    0.5, 0.84,
    r"$t=0.10$ · $\gamma=2$ · GLM-MHD · RK2 · CFL 0.4 · Outflow"
    f"\n{setup} · Reference: 8,192-cell HLLD–PLM",
    ha="center", va="center",
  )

  ref_x, ref_values = reference
  for panel, (ax, field) in enumerate(zip(axes.flat, panels)):
    sns.lineplot(x=ref_x, y=ref_values[field], ax=ax, estimator=None, errorbar=None,
                 color="black", label="Reference", lw=1.6, legend=False, zorder=2)
    for label, (x, values), color, style in curves:
      sns.lineplot(x=x, y=values[field], ax=ax, estimator=None, errorbar=None,
                   color=color, ls=style, label=label, lw=1.6, legend=False, zorder=3)
    ax.set(title=TITLES[field], xlabel=r"$x$", ylabel=SYMBOLS[field])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if zooms:
      xlim, ylim = zooms[panel]
      ax.set(xlim=xlim, ylim=ylim)
      ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    else:
      ax.set_xlim(0, 1)
      ax.xaxis.set_major_locator(MultipleLocator(0.2))
    if rows == 2 and panel < 2:
      ax.set_xlabel("")

  fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center",
             ncol=len(curves) + 1, frameon=False, bbox_to_anchor=(0.5, 0.025))
  sns.despine(fig=fig)
  fig.savefig(path, dpi=300)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, default=ROOT / "test/brio-wu-study")
  output = parser.parse_args().output_dir
  sns.set_theme(style="darkgrid", rc={
    "font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 12,
    "axes.labelsize": 14, "axes.titlesize": 16, "figure.titlesize": 18,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
  })
  blue, orange, green = sns.color_palette("colorblind", n_colors=3)
  reference = profile(output, "hlld", "plm", 8192)
  hlld_plm = {n: profile(output, "hlld", "plm", n) for n in (128, 256, 512)}
  plot(
    output / "brio_wu_riemann_solvers.png", "Riemann Solvers and Reconstruction", "512 cells",
    reference,
    [
      ("Rusanov · Donor cell", profile(output, "rusanov", "dc", 512), blue, "-"),
      ("HLLD · Donor cell", profile(output, "hlld", "dc", 512), orange, "--"),
      ("HLLD · Harmonic PLM", hlld_plm[512], green, "-."),
    ],
    (0, 1, 2, 3),
  )
  plot(
    output / "brio_wu_spatial_resolution.png", "Spatial Resolution", "HLLD · Harmonic PLM",
    reference,
    [(f"{n} cells", hlld_plm[n], color, style)
     for n, color, style in zip((128, 256, 512), (blue, orange, green), ("-", "--", "-."))],
    (0, 3), zooms=(((0.43, 0.72), (0.08, 0.88)), ((0.43, 0.70), (-1.0, 0.67))),
  )


if __name__ == "__main__":
  main()
