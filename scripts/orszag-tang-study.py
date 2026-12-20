"""Generate the presentation figures and movie from two saved Orszag–Tang runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import cmasher as cmr
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.text import Text
from matplotlib.ticker import LogLocator, MaxNLocator
import seaborn as sns
from numpy.typing import NDArray

from phdf import discover_snapshots, load_slice


ROOT = Path(__file__).resolve().parents[1]
FINAL_TIME = 0.5
FRAME_TIMES = np.linspace(0, FINAL_TIME, 501)
DIVB_FLOOR = 1e-14
METHODS = ("GLM-MHD", "CT-MHD")
OPERATORS = ("Centered differences", "Face-flux differences")
SUBTITLE = r"$512 \times 512$ · Periodic · HLLD · Harmonic PLM · RK2 · CFL 0.4"
FloatArray = NDArray[np.float64]
History = tuple[FloatArray, FloatArray]


@dataclass
class Run:
  times: FloatArray
  density: NDArray[np.float32]
  divergence: NDArray[np.float32]
  peaks: FloatArray
  pressure: FloatArray
  extent: FloatArray


def load_run(directory: Path) -> Run:
  """Load density and native divergence at saved times, plus final pressure."""
  paths = discover_snapshots(directory, "*.phdf")
  final = load_slice(paths[-1], include_pressure=True)
  if final.ndim != 2 or final.density.shape != (512, 512) or final.time != FINAL_TIME:
    raise ValueError(f"{directory}: expected a 512×512 run ending at t={FINAL_TIME}")
  if final.pressure is None or not np.isfinite(final.pressure).all():
    raise ValueError(f"{directory}: missing or nonfinite final pressure")
  times = np.empty(len(paths))
  peaks = np.empty(len(paths))
  density = np.empty((len(paths), *final.density.shape), dtype=np.float32)
  divergence = np.empty_like(density)
  for index, path in enumerate(paths):
    frame = final if index == len(paths) - 1 else load_slice(path)
    times[index] = frame.time
    peaks[index] = frame.peak_divb
    density[index] = frame.density
    divergence[index] = frame.divb
  if len(times) < len(FRAME_TIMES) or times[0] != 0 or np.any(np.diff(times) <= 0):
    raise ValueError(f"{directory}: missing snapshots or unexpected time sampling")
  return Run(times, density, divergence, peaks, final.pressure, final.bounds[:2].ravel())


def history(path: Path) -> History:
  """Read the solver's volume-integrated conserved quantities at full precision."""
  columns = {}
  with path.open() as stream:
    for line in stream:
      if not line.startswith("#"):
        break
      columns.update({name: int(i) - 1 for i, name in re.findall(r"\[(\d+)\]=(\S+)", line)})
  values = np.loadtxt(path)
  times = values[:, columns["time"]]
  quantities = values[:, [columns["mass"], columns["tot-E"]]]
  if times[0] != 0 or times[-1] != FINAL_TIME or not np.isfinite(quantities).all():
    raise ValueError(f"{path}: incomplete conservation history")
  relative_error = np.abs(quantities - quantities[0]) / np.abs(quantities[0])
  return times, relative_error


def plot_header(fig: Figure, title: str) -> None:
  fig.suptitle(title, y=0.965)
  fig.text(0.5, 0.89, SUBTITLE, ha="center", va="center")


def temporal_plots(output: Path, runs: list[Run], histories: list[History]) -> None:
  colors = sns.color_palette("colorblind", n_colors=2)
  styles = ("-", "--")
  fig, ax = plt.subplots(figsize=(11.2, 6.3))
  fig.subplots_adjust(left=0.14, right=0.95, bottom=0.21, top=0.80)
  plot_header(fig, "Orszag–Tang Vortex - Magnetic Divergence")
  for run, method, operator, color, style in zip(runs, METHODS, OPERATORS, colors, styles):
    nonzero = run.peaks > 0
    ax.plot(run.times[nonzero], run.peaks[nonzero], color=color, ls=style, lw=1.7,
            label=f"{method} · {operator.lower()}")
  ax.set(xlim=(0, FINAL_TIME), yscale="log", xlabel=r"Time $t$",
         ylabel=r"$\max_{\mathrm{domain}}|\nabla\cdot\mathbf{B}|$")
  fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
             bbox_to_anchor=(0.5, 0.045))
  fig.text(0.5, 0.032, "Zero values are omitted on the logarithmic axis.",
           ha="center", fontsize=11, color="0.3")
  sns.despine(fig=fig)
  fig.savefig(output / "orszag_tang_divergence.png", dpi=300)
  plt.close(fig)

  fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.3), sharex=True)
  fig.subplots_adjust(left=0.12, right=0.95, bottom=0.22, top=0.75, wspace=0.35)
  plot_header(fig, "Orszag–Tang Vortex - Conservation")
  panels = zip(axes, ("Total Mass", "Total Energy"), ("M", "E"))
  for index, (ax, title, symbol) in enumerate(panels):
    for (times, error), method, color, style in zip(histories, METHODS, colors, styles):
      ax.plot(times, error[:, index], color=color, ls=style, lw=1.4, label=method)
    ax.set(title=title, xlabel=r"Time $t$", xlim=(0, FINAL_TIME),
           ylabel=rf"$|{symbol}(t)-{symbol}(0)|\,/\,|{symbol}(0)|$")
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
  fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
             bbox_to_anchor=(0.5, 0.06))
  fig.text(
    0.5, 0.035, r"GLM damps $\psi$ only; there is no energy source and total energy excludes $\psi$.",
    ha="center", fontsize=11, color="0.3",
  )
  sns.despine(fig=fig)
  fig.savefig(output / "orszag_tang_conservation.png", dpi=300)
  plt.close(fig)


def limits(fields: Sequence[NDArray[np.floating]]) -> Normalize:
  return Normalize(vmin=min(float(field.min()) for field in fields),
                   vmax=max(float(field.max()) for field in fields))


def field_panels(
  extent: FloatArray, norms: tuple[Normalize, Normalize], *, movie: bool = False,
) -> tuple[Figure, list[list[AxesImage]], Text]:
  """Make square panels with fixed geometry and one colorbar per column."""
  fig = plt.figure(figsize=(12.8, 7.2))
  title = "Density and Magnetic Divergence" if movie else "Density and Gas Pressure"
  plot_header(fig, f"Orszag–Tang Vortex - {title}")
  fig.text(0.484, 0.84, r"$t=$", ha="right", va="baseline", fontsize=14)
  time_label = fig.text(0.490, 0.84, "", ha="left", va="baseline", fontsize=14)
  x_positions = (0.26, 0.56)
  y_positions = (0.451, 0.092)
  height = 0.319
  width = height * 7.2 / 12.8
  colormaps = (cmr.cosmic, "inferno" if movie else "viridis")
  second_title = "Magnetic Divergence" if movie else "Gas Pressure"
  second_label = r"$|\nabla\cdot\mathbf{B}|$" if movie else r"$p$"
  images: list[list[AxesImage]] = [[], []]
  for col, (x, name, symbol, cmap, norm) in enumerate(zip(
    x_positions, ("Density", second_title), (r"$\rho$", second_label), colormaps, norms,
  )):
    fig.text(x + width / 2, 0.803, name, ha="center", fontsize=16)
    for row, y in enumerate(y_positions):
      ax = fig.add_axes((x, y, width, height))
      images[row].append(ax.imshow(
        np.zeros((2, 2)), extent=extent, origin="lower", aspect="equal",
        interpolation="nearest", cmap=cmap, norm=norm,
      ))
      ax.set(xticks=(-0.5, 0, 0.5), yticks=(-0.5, 0, 0.5))
      ax.grid(False)
      ax.tick_params(labelbottom=row == 1, labelleft=col == 0, pad=2)
      if row == 1:
        ax.set_xlabel(r"$x_1$", labelpad=2)
      if col == 0:
        ax.set_ylabel(r"$x_2$", labelpad=2)
    cax = fig.add_axes((x + width + 0.012, y_positions[1], 0.014,
                        y_positions[0] + height - y_positions[1]))
    bar = fig.colorbar(images[0][col], cax=cax, label=symbol)
    bar.locator = LogLocator(numticks=8) if isinstance(norm, LogNorm) else MaxNLocator(nbins=6)
    bar.update_ticks()

  for row, (method, y) in enumerate(zip(METHODS, y_positions)):
    center = y + height / 2
    fig.text(0.197, center, method, ha="right", va="center", fontsize=16)
    if movie:
      fig.text(0.197, center - 0.043, OPERATORS[row], ha="right", fontsize=11, color="0.3")
  if movie:
    fig.text(0.5, 0.016, r"Divergence values below $10^{-14}$ use the lowest color.",
             ha="center", va="center", fontsize=11, color="0.3")
  return fig, images, time_label


def spatial_comparison(output: Path, runs: list[Run]) -> None:
  density = [run.density[-1] for run in runs]
  pressure = [run.pressure for run in runs]
  fig, images, time_label = field_panels(runs[0].extent, (limits(density), limits(pressure)))
  for row, (rho, gas_pressure) in enumerate(zip(density, pressure)):
    images[row][0].set_data(rho)
    images[row][1].set_data(gas_pressure)
  time_label.set_text(f"{FINAL_TIME:.3f}")
  fig.savefig(output / "orszag_tang_comparison.png", dpi=300)
  plt.close(fig)


def movie_fields(
  run: Run, time: float,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
  """Linearly align saved visualization fields to a common display time."""
  if time == run.times[0]:
    return run.density[0], run.divergence[0]
  high = np.searchsorted(run.times, time)
  low = high - 1
  fraction = (time - run.times[low]) / (run.times[high] - run.times[low])
  density = (1 - fraction) * run.density[low] + fraction * run.density[high]
  divergence = (1 - fraction) * run.divergence[low] + fraction * run.divergence[high]
  return density, divergence


def animation(output: Path, runs: list[Run]) -> None:
  density_norm = limits([run.density for run in runs])
  peak = max(run.peaks.max() for run in runs)
  divb_norm = LogNorm(vmin=DIVB_FLOOR, vmax=10 ** np.ceil(np.log10(peak)))
  fig, images, time_label = field_panels(runs[0].extent, (density_norm, divb_norm), movie=True)
  writer = FFMpegWriter(fps=30, codec="libx264",
                        extra_args=["-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart"])
  with writer.saving(fig, output / "orszag_tang_animation.mp4", dpi=150):
    for time in FRAME_TIMES:
      time_label.set_text(f"{time:.3f}")
      for row, run in enumerate(runs):
        density, divergence = movie_fields(run, time)
        images[row][0].set_data(density)
        images[row][1].set_data(np.maximum(divergence, DIVB_FLOOR))
      writer.grab_frame()
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, default=ROOT / "test/orszag-tang-study")
  output = parser.parse_args().output_dir
  if not FFMpegWriter.isAvailable():
    parser.error("FFmpeg is required to render the movie.")
  sns.set_theme(style="darkgrid", rc={
    "font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 12,
    "axes.labelsize": 14, "axes.titlesize": 16, "figure.titlesize": 18,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
  })
  directories = [output / "runs" / mode for mode in ("glm", "ct")]
  runs = [load_run(directory) for directory in directories]
  if not np.array_equal(runs[0].extent, runs[1].extent):
    raise ValueError("GLM and CT domains do not match.")
  histories = [history(directory / "parthenon.out1.hst") for directory in directories]
  for method, run, (_, error) in zip(METHODS, runs, histories):
    print(f"{method}: {len(run.times)} snapshots; max div B {run.peaks.max():.3e}; "
          f"peak relative mass/energy errors {error.max(axis=0)}", flush=True)
  spatial_comparison(output, runs)
  temporal_plots(output, runs, histories)
  print(f"Rendering {len(FRAME_TIMES)} synchronized frames", flush=True)
  animation(output, runs)


if __name__ == "__main__":
  main()
