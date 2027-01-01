"""Wavefront OBJ files: read and write surface, line and point meshes.

- ``v x y z`` -> points (a fourth, weight value is ignored).
- ``f`` -> tri3 / quad4 (other polygons are refused); ``l`` -> line2 (a polyline of n
  points -> n - 1 segments); ``p`` -> vertex cells. Indices may be ``v``, ``v/vt``,
  ``v//vn`` or ``v/vt/vn``, 1-based or negative (relative to the end).
- ``g name ...`` and ``o name`` -> cell sets: each cell belongs to the groups and the
  object named last before it.
- Normals, texture coordinates, materials and smoothing groups are ignored.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..mesh import CellBlock, Mesh

__all__ = ["read", "write"]

_ORDER = ("vertex", "line2", "tri3", "quad4")


def _index(token: str, n_points: int, line: int) -> int:
    i = int(token.split("/", 1)[0])
    if i > 0:
        return i - 1
    if i < 0:
        return n_points + i
    raise ValueError(f"OBJ line {line}: vertex index 0")


def read(path: str | Path) -> Mesh:
    """Read an OBJ file: one block per cell type (vertex, line2, tri3, quad4, as present)."""
    coords: list[list[str]] = []
    cells: dict[str, list[list[int]]] = {name: [] for name in _ORDER}
    membership: dict[str, list[tuple[str, ...]]] = {name: [] for name in _ORDER}
    groups: tuple[str, ...] = ()
    obj: tuple[str, ...] = ()
    with open(path, encoding="latin-1") as f:
        for number, raw in enumerate(f, 1):
            words = raw.split("#", 1)[0].split()
            if not words:
                continue
            key = words[0]
            if key == "v":
                coords.append(words[1:4])
            elif key in ("f", "l", "p"):
                ids = [_index(t, len(coords), number) for t in words[1:]]
                sets = obj + tuple(g for g in groups if g not in obj)
                if key == "f":
                    if len(ids) not in (3, 4):
                        raise ValueError(
                            f"OBJ line {number}: faces of {len(ids)} vertices are not supported "
                            "(only triangles and quads)"
                        )
                    name = "tri3" if len(ids) == 3 else "quad4"
                    parts = [ids]
                elif key == "l":
                    if len(ids) < 2:
                        raise ValueError(f"OBJ line {number}: a line needs two points")
                    name, parts = "line2", [ids[i : i + 2] for i in range(len(ids) - 1)]
                else:
                    name, parts = "vertex", [[i] for i in ids]
                cells[name] += parts
                membership[name] += [sets] * len(parts)
            elif key == "g":
                groups = tuple(words[1:])
            elif key == "o":
                obj = (" ".join(words[1:]),) if len(words) > 1 else ()

    points = np.array(coords, dtype=np.float64) if coords else np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("OBJ vertices must have 2 or 3 coordinates")
    blocks: list[CellBlock] = []
    cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
    for name in _ORDER:
        if not cells[name]:
            continue
        b = len(blocks)
        blocks.append(CellBlock(name, np.array(cells[name], dtype=np.int64)))
        per_set: dict[str, list[int]] = {}
        for i, sets in enumerate(membership[name]):
            for s in sets:
                per_set.setdefault(s, []).append(i)
        for s, ids in per_set.items():
            cell_sets.setdefault(s, {})[b] = np.array(ids, dtype=np.int64)
    return Mesh(points, blocks, cell_sets=cell_sets)


def write(path: str | Path, mesh: Mesh) -> None:
    """Write the mesh's vertex, line2, tri3 and quad4 cells as OBJ.

    Other cell types are an error (decision 2). Cell sets become groups (``g``): cells are
    written in runs of the same set membership, each after a ``g`` line naming its sets;
    set names must not contain whitespace. Point sets, point data and cell data cannot
    be stored and are left out with a warning. Coordinates are written exactly.
    """
    for b in mesh.blocks:
        if b.type not in _ORDER:
            raise ValueError(f"OBJ holds vertex, line2, tri3 and quad4 cells, not {b.type}")
    for name in mesh.cell_sets:
        if not name or re.search(r"\s", name):
            raise ValueError(f"OBJ group names cannot be empty or contain whitespace: {name!r}")
    lost = [
        what
        for what, present in (
            ("point sets", mesh.point_sets),
            ("point data", mesh.point_data),
            ("cell data", any(b.cell_data for b in mesh.blocks)),
        )
        if present
    ]
    if lost:
        warnings.warn(f"OBJ cannot store {', '.join(lost)}; not written", stacklevel=2)

    pts = mesh.points
    lines = ["# written by meshferry"]
    lines += [("v " + " ".join(map(repr, p))) for p in pts.tolist()]
    names = list(mesh.cell_sets)
    for b, block in enumerate(mesh.blocks):
        member = np.zeros((len(block), len(names)), dtype=bool)
        for j, name in enumerate(names):
            ids = mesh.cell_sets[name].get(b)
            if ids is not None:
                member[np.asarray(ids, dtype=np.int64), j] = True
        key = {"vertex": "p", "line2": "l", "tri3": "f", "quad4": "f"}[block.type]
        current = None
        for i, cell in enumerate((block.cells + 1).tolist()):
            sets = tuple(names[j] for j in np.flatnonzero(member[i]))
            if sets != current:
                lines.append("g " + " ".join(sets) if sets else "g")
                current = sets
            lines.append(key + " " + " ".join(map(str, cell)))
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")
