"""Read primitive fields and native magnetic divergence from Parthenon snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray


@dataclass
class Slice:
  density: NDArray[np.float64]
  divb: NDArray[np.float64]
  bounds: NDArray[np.float64]
  time: float
  method: str
  peak_divb: float
  ndim: int
  pressure: NDArray[np.float64] | None = None


def discover_snapshots(directory: Path, pattern: str) -> list[Path]:
  """Order snapshots by time and prefer the final snapshot if a time is repeated."""
  snapshots: dict[float, Path] = {}
  series: set[str] = set()
  for path in sorted(directory.glob(pattern)):
    with h5py.File(path, "r") as handle:
      if "prim" not in handle:
        continue
      series.add(path.name.rsplit(".", 2)[0])
      time = float(handle["Info"].attrs["Time"])
      if time not in snapshots or path.name.endswith(".final.phdf"):
        snapshots[time] = path
  if not snapshots:
    raise ValueError(f"No snapshots containing prim found in {directory} with {pattern!r}")
  if len(series) != 1:
    raise ValueError("Found multiple snapshot series; select one with --pattern")
  return [snapshots[time] for time in sorted(snapshots)]


def primitive_components(info: h5py.AttributeManager) -> list[str]:
  """Read prim's component labels, even when other datasets precede it."""
  names = np.asarray(info["OutputDatasetNames"]).astype(str).tolist()
  counts = np.atleast_1d(info["NumComponents"])
  index = names.index("prim")
  offset = int(sum(counts[:index]))
  components = np.asarray(info["ComponentNames"]).astype(str).tolist()
  return components[offset : offset + int(counts[index])]


def load_slice(path: Path, *, include_pressure: bool = False) -> Slice:
  """Assemble the domain in (z, y, x) order and take the central x3 slice."""
  with h5py.File(path, "r") as handle:
    info = handle["Info"].attrs
    if info["Multilevel"] or info["Coordinates"] != "UniformCartesian":
      raise ValueError(f"{path.name}: expected a single-level uniform Cartesian mesh")

    ndim = int(info["NumDims"])
    shape = np.asarray(info["RootGridSize"], dtype=int)[::-1]
    ghosts = np.zeros(3, dtype=int)
    if info["IncludesGhost"]:
      ghosts[3 - ndim :] = int(info["NGhost"])
    block_shape = np.asarray(info["MeshBlockSize"], dtype=int)[::-1] - 2 * ghosts
    locations = np.asarray(handle["LogicalLocations"], dtype=int)[:, ::-1]
    blocks = shape // block_shape
    if (
      np.any(shape % block_shape)
      or np.any(locations < 0)
      or np.any(locations >= blocks)
      or len(np.unique(locations, axis=0)) != np.prod(blocks)
      or len(locations) != np.prod(blocks)
    ):
      raise ValueError(f"{path.name}: mesh blocks do not tile the domain")

    domain = np.asarray(info["RootGridDomain"]).reshape(3, 3)
    bounds = domain[:, :2]
    spacing = (bounds[:, 1] - bounds[:, 0]) / shape[::-1]
    prim = handle["prim"]
    names = primitive_components(info)
    magnetic = [f"prim_magnetic_field_{direction + 1}" for direction in range(ndim)]
    if not all(name in names for name in magnetic):
      raise ValueError(f"{path.name}: divB requires magnetic fields in prim")
    face_field = handle.get("Bface")
    if face_field is None and "prim_psi" not in names:
      raise ValueError(f"{path.name}: CT divergence requires Bface; output variables = prim, Bface")

    interior = tuple(slice(int(g), int(g + n)) for g, n in zip(ghosts, block_shape))
    starts = locations * block_shape
    destinations = [
      tuple(slice(int(s), int(s + n)) for s, n in zip(start, block_shape)) for start in starts
    ]

    def assemble(component: str) -> NDArray[np.float64]:
      values = np.empty(tuple(shape), dtype=np.float64)
      index = names.index(component)
      for block, destination in enumerate(destinations):
        values[destination] = prim[(block, index, *interior)]
      return values

    density = assemble("prim_density")
    divb = np.zeros_like(density)
    if face_field is not None:
      # Face components share a padded array. Take n+1 samples only on the normal axis.
      for direction in range(ndim):
        axis = 2 - direction
        faces = list(interior)
        faces[axis] = slice(interior[axis].start, interior[axis].stop + 1)
        for block, destination in enumerate(destinations):
          values = np.asarray(face_field[(block, direction, *faces)], dtype=np.float64)
          divb[destination] += np.diff(values, axis=axis) / spacing[direction]
      method = "Face-centered"
    else:
      boundaries = np.asarray(info["BoundaryConditions"]).astype(str)
      for direction, component in enumerate(magnetic):
        axis = 2 - direction
        field = assemble(component)
        dx = spacing[direction]
        if np.all(boundaries[2 * direction : 2 * direction + 2] == "periodic"):
          divb += (np.roll(field, -1, axis=axis) - np.roll(field, 1, axis=axis)) / (2 * dx)
        else:
          divb += np.gradient(field, dx, axis=axis, edge_order=min(2, shape[axis] - 1))
      method = "Cell-centered"

    plane = (shape[0] // 2, 0) if ndim == 1 else (shape[0] // 2,)
    np.abs(divb, out=divb)
    density_plane, divb_plane = density[plane].copy(), divb[plane].copy()
    peak_divb = float(divb.max())
    if not np.isfinite(density_plane).all() or not np.isfinite(peak_divb):
      raise ValueError(f"{path.name}: plotted density or magnetic divergence is nonfinite")
    pressure = assemble("prim_pressure")[plane].copy() if include_pressure else None
    return Slice(
      density_plane, divb_plane, bounds, float(info["Time"]), method, peak_divb, ndim, pressure,
    )
