"""Animate density and magnetic divergence from single-level romero-mhd PHDF snapshots.

Rendering uses h5py, NumPy, Matplotlib, CMasher, and FFmpeg.
"""

from __future__ import annotations

import argparse
import multiprocessing
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import cmasher as cmr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from phdf import discover_snapshots, load_slice


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("-i", "--input-dir", required=True, type=Path)
  parser.add_argument("-o", "--output-dir", type=Path, default=Path("."))
  parser.add_argument("--pattern", default="*.phdf", help="Glob for one snapshot series.")
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--fps", type=int, default=24)
  args = parser.parse_args()
  if args.jobs < 1 or args.fps < 1:
    parser.error("--jobs and --fps must be positive")
  return args


def run_title(path: Path) -> tuple[str, str]:
  """Read the problem name and solver settings from the embedded input deck."""
  with h5py.File(path, "r") as handle:
    deck = handle["Input"].attrs.get("File", "") if "Input" in handle else ""
    deck = deck.decode() if isinstance(deck, bytes) else str(deck)
    default_fluid = "ctmhd" if "Bface" in handle else "glmmhd"

  settings = {}
  block = ""
  for line in deck.splitlines():
    line = line.partition("#")[0].strip()
    if line.startswith("<") and line.endswith(">"):
      block = line[1:-1]
    elif "=" in line:
      key, value = line.split("=", 1)
      settings[block, key.strip()] = value.strip()

  problems = {
    "cpaw": "Circularly Polarized Alfvén Wave",
    "rt": "Rayleigh–Taylor Instability",
    "brio_wu": "Brio–Wu Shock Tube",
    "orszag_tang": "Orszag–Tang Vortex",
  }
  problem = settings.get(("job", "problem_id"), path.parent.name)
  title = problems.get(problem, problem.replace("_", " ").replace("-", " ").title())
  fluid = settings.get(("hydro", "fluid"), default_fluid)
  scheme = {"ctmhd": "CT-MHD", "glmmhd": "GLM-MHD"}.get(fluid, fluid.upper())
  integrator = settings.get(("parthenon/time", "integrator"))
  return title, f"{scheme} · {integrator.upper()}" if integrator else scheme


def slice_limits(path: Path) -> tuple[float, float, float]:
  frame = load_slice(path)
  return float(frame.density.min()), float(frame.density.max()), float(frame.divb.max())


# Match the typography of the tensor analysis script's yt slice plots.
@plt.rc_context({
  "font.family": "STIXGeneral",
  "mathtext.fontset": "cm",
  "font.size": 11,
  "axes.labelsize": 16,
  "axes.titlesize": 16,
  "figure.titlesize": 16,
  "xtick.labelsize": 11,
  "ytick.labelsize": 11,
})
def render_frame(
  task: tuple[int, Path],
  frame_dir: Path,
  density_limits: tuple[float, float],
  divb_limits: tuple[float, float],
  title: str,
  scheme: str,
) -> None:
  index, path = task
  frame = load_slice(path)
  figure_height = 4.6
  if frame.density.ndim == 2:
    width, height = np.diff(frame.bounds[:2], axis=1).ravel()
    figure_height = float(np.clip(2.5 + 3.4 * height / width, 4.2, 6.0))
  fig, axes = plt.subplots(1, 2, figsize=(11, figure_height), sharex=True)
  fig.subplots_adjust(left=0.085, right=0.92, bottom=0.20, top=0.69, wspace=0.35)
  fig.suptitle(f"{title} - {scheme}", y=0.96)
  # Keep the static label and changing digits on a shared, fixed baseline.
  title_size = plt.rcParams["figure.titlesize"]
  fig.text(0.486, 0.81, r"$t=$", ha="right", va="baseline", fontsize=title_size)
  fig.text(0.493, 0.81, f"{frame.time:.3f}", va="baseline", fontsize=title_size)
  divb_min = divb_limits[0]
  divb = np.maximum(frame.divb, divb_min)
  if frame.density.ndim == 1:
    left, right = frame.bounds[0]
    dx = (right - left) / frame.density.size
    x = left + (np.arange(frame.density.size) + 0.5) * dx
    axes[0].plot(x, frame.density, color="#245d83", linewidth=1.8)
    axes[0].set(ylim=density_limits, ylabel=r"$\rho$")
    axes[1].semilogy(x, divb, color="#a04538", linewidth=1.8)
    axes[1].set(ylim=divb_limits, ylabel=r"$|\nabla\cdot\mathbf{B}|$")
    for ax in axes:
      ax.set(xlim=(left, right))
  else:
    extent = frame.bounds[:2].ravel()
    density_plot = axes[0].imshow(
      frame.density,
      extent=extent,
      origin="lower",
      interpolation="nearest",
      cmap=cmr.cosmic,
      vmin=density_limits[0],
      vmax=density_limits[1],
    )
    divb_plot = axes[1].imshow(
      divb,
      extent=extent,
      origin="lower",
      interpolation="nearest",
      cmap="inferno",
      norm=LogNorm(*divb_limits),
    )
    for ax, image, label in zip(
      axes, (density_plot, divb_plot), (r"$\rho$", r"$|\nabla\cdot\mathbf{B}|$")
    ):
      color_axis = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.12)
      colorbar = fig.colorbar(image, cax=color_axis, label=label)
      if image is density_plot:
        colorbar.locator = MaxNLocator(nbins=5)
        colorbar.formatter.set_useOffset(False)
        colorbar.update_ticks()
      ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].set_ylabel(r"$x_2$")
    axes[1].tick_params(labelleft=False)
  for ax, panel_title in zip(axes, ("Density", "Magnetic Divergence")):
    ax.set_title(panel_title, pad=20)
    ax.set_xlabel(r"$x_1$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
  scope = "Volume max" if frame.ndim == 3 else "maximum"
  axes[1].annotate(
    rf"{frame.method} · {scope} $|\nabla\cdot\mathbf{{B}}|$ = {frame.peak_divb:.2e}",
    xy=(0.5, 1),
    xycoords="axes fraction",
    xytext=(0, 6),
    textcoords="offset points",
    ha="center",
    va="baseline",
    fontsize=12,
    color="0.3",
  )
  fig.savefig(frame_dir / f"{index:06d}.png", dpi=150)
  plt.close(fig)


def main() -> None:
  args = parse_args()
  ffmpeg = shutil.which("ffmpeg")
  if ffmpeg is None:
    raise SystemExit("ffmpeg is required to encode the MP4")

  input_dir = args.input_dir.expanduser().resolve()
  output_dir = args.output_dir.expanduser()
  try:
    snapshots = discover_snapshots(input_dir, args.pattern)
    title, scheme = run_title(snapshots[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"density-divb-{input_dir.name}.mp4"
    print(f"Scanning {len(snapshots)} snapshots for fixed color limits", flush=True)
    with (
      tempfile.TemporaryDirectory(dir=output_dir, prefix=".density-divb-frames-") as temp,
      ProcessPoolExecutor(
        max_workers=min(args.jobs, len(snapshots)), mp_context=multiprocessing.get_context("spawn")
      ) as pool,
    ):
      low, high, max_divb = zip(*pool.map(slice_limits, snapshots))
      density_min, density_max = min(low), max(high)
      if density_min == density_max:
        padding = max(abs(density_min) * 1e-6, 1e-12)
        density_min -= padding
        density_max += padding
      peak_divb = max(max_divb)
      divb_max = max(peak_divb, np.finfo(float).tiny * 1e6) if peak_divb else 1e-15
      divb_limits = (divb_max * 1e-6, divb_max)
      frame_dir = Path(temp)
      render = partial(
        render_frame,
        frame_dir=frame_dir,
        density_limits=(density_min, density_max),
        divb_limits=divb_limits,
        title=title,
        scheme=scheme,
      )
      print("Rendering density and divB frames", flush=True)
      for _ in pool.map(render, enumerate(snapshots)):
        pass
      print("Encoding MP4 with FFmpeg", flush=True)
      subprocess.run(
        [
          ffmpeg,
          "-y",
          "-loglevel",
          "error",
          "-framerate",
          str(args.fps),
          "-i",
          str(frame_dir / "%06d.png"),
          "-vf",
          "pad=ceil(iw/2)*2:ceil(ih/2)*2",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-crf",
          "20",
          str(output),
        ],
        check=True,
      )
  except (OSError, ValueError, subprocess.CalledProcessError) as error:
    raise SystemExit(str(error)) from error
  print(f"Saved {output}", flush=True)


if __name__ == "__main__":
  main()
