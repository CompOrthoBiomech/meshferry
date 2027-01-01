"""STL files (ASCII and binary): read and write triangle surfaces.

STL stores each triangle with its own three vertices. The reader merges vertices with
identical coordinates (so the surface is connected); the facet normals in the file are
ignored (they follow from the vertex order). ASCII files with several named solids give
one cell set per solid name.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..mesh import CellBlock, Mesh

__all__ = ["read", "write"]

_FACET = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
_SOLID = re.compile(rb"^[ \t]*solid\b[ \t]*([^\r\n]*)\r?$(.*?)^[ \t]*endsolid\b[^\n]*$", re.MULTILINE | re.DOTALL)
_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")


def _is_binary(data: bytes) -> bool:
    if len(data) < 84:
        return False
    (count,) = np.frombuffer(data[80:84], "<u4")
    return len(data) == 84 + 50 * int(count)


def _merge(corners: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Unique points in order of first use, and each corner's point index."""
    _, first, inverse = np.unique(corners, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)  # unique rows, by first appearance
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return corners[first[order]], rank[inverse.ravel()]


def read(path: str | Path) -> Mesh:
    """Read an STL file (ASCII or binary) as one tri3 block."""
    data = Path(path).read_bytes()
    names: list[str] = []
    counts: list[int] = []
    if _is_binary(data):
        (count,) = np.frombuffer(data[80:84], "<u4")
        facets = np.frombuffer(data, _FACET, count=int(count), offset=84)
        corners = facets["vertices"].reshape(-1, 3).astype(np.float64)
    elif data.lstrip()[:5].lower() == b"solid":
        parts = []
        for m in _SOLID.finditer(data):
            values = _VERTEX.findall(m.group(2))
            if len(values) % 3:
                raise ValueError(f"STL solid {m.group(1).decode(errors='replace')!r}: vertices not in threes")
            parts.append(np.array(values, dtype=np.float64).reshape(-1, 3))
            names.append(m.group(1).decode("latin-1").strip())
            counts.append(len(values) // 3)
        if not parts:
            raise ValueError("ASCII STL without a complete solid ... endsolid")
        corners = np.concatenate(parts)
    else:
        raise ValueError("not an STL file (binary size does not match its triangle count, and no 'solid')")

    points, index = _merge(corners)
    cells = index.reshape(-1, 3)
    cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
    if len(names) > 1:
        starts = np.cumsum([0, *counts])
        for name, a, b in zip(names, starts[:-1], starts[1:], strict=True):
            if name and b > a:
                ids = np.arange(a, b, dtype=np.int64)
                cell_sets[name] = {0: np.union1d(cell_sets[name][0], ids) if name in cell_sets else ids}
    return Mesh(points, [CellBlock("tri3", cells)] if len(cells) else [], cell_sets=cell_sets)


def _normals(p: NDArray) -> NDArray:
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, length, out=np.zeros_like(n), where=length > 0)


def write(path: str | Path, mesh: Mesh, *, binary: bool = True, name: str = "meshferry") -> None:
    """Write the mesh's triangles as STL.

    STL holds only triangles: any block other than tri3 is an error (decision 2). Binary
    STL stores coordinates as float32; ASCII keeps them exactly. In ASCII, cell sets that
    split the triangles (each in exactly one set) become one solid each; otherwise one
    solid `name`. Point data, cell data and point sets cannot be stored.
    """
    for b in mesh.blocks:
        if b.type != "tri3":
            raise ValueError(f"STL holds only tri3 cells, not {b.type}; write only the triangle blocks")
    cells = np.concatenate([b.cells for b in mesh.blocks]) if mesh.blocks else np.empty((0, 3), np.int64)
    pts = mesh.points if mesh.points.shape[1] == 3 else np.column_stack([mesh.points, np.zeros(len(mesh.points))])
    tri = pts[cells]
    normals = _normals(tri)
    if binary:
        facets = np.zeros(len(cells), _FACET)
        facets["normal"] = normals
        facets["vertices"] = tri
        header = f"binary STL written by meshferry: {name}".encode("latin-1")[:80].ljust(80)
        Path(path).write_bytes(header + np.array([len(cells)], "<u4").tobytes() + facets.tobytes())
        return
    lines = []
    for solid, ids in _solids(mesh, len(cells), name):
        lines.append(f"solid {solid}")
        for i in ids.tolist():
            lines.append("  facet normal {!r} {!r} {!r}".format(*normals[i].tolist()))
            lines.append("    outer loop")
            for v in tri[i].tolist():
                lines.append("      vertex {!r} {!r} {!r}".format(*v))
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {solid}")
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")


def _solids(mesh: Mesh, n: int, name: str) -> list[tuple[str, NDArray[np.int64]]]:
    """[(solid name, triangle indices)]: the cell sets if they split the triangles, else one."""
    starts = np.cumsum([0, *(len(b) for b in mesh.blocks)])
    owner = np.full(n, -1)
    sets = list(mesh.cell_sets.items())
    for k, (_, members) in enumerate(sets):
        for b, ids in members.items():
            idx = starts[b] + np.asarray(ids, dtype=np.int64)
            if np.any(owner[idx] >= 0):
                return [(name, np.arange(n))]
            owner[idx] = k
    if not sets or np.any(owner < 0):
        return [(name, np.arange(n))]
    return [(s, np.flatnonzero(owner == k)) for k, (s, _) in enumerate(sets)]
