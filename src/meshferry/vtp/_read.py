"""VTP (VTK XML PolyData) reader.

Same data layouts as VTU (ASCII, inline binary, appended raw or base64, zlib or lzma,
UInt32/UInt64 headers, either byte order, several pieces); the decoding is shared with
`meshferry.vtu`. PolyData has four kinds of cells, in this order in the cell data:

- Verts: one point each -> vertex (a poly-vertex of n points -> n vertices);
- Lines: two points -> line2 (a polyline of n points -> n - 1 line2);
- Strips: triangle strips of n points -> n - 2 tri3 (alternate ones flipped so all keep
  the strip's orientation);
- Polys: 3 points -> tri3, 4 -> quad4; other polygons are refused.

A cell split into several keeps its cell data and set membership on each part.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..mesh import CellBlock, Mesh
from ..vtu._read import SET_PREFIX, _by_name, _is_set, _Layout, _layout, _split_appended

SECTIONS = ("Verts", "Lines", "Strips", "Polys")


def _section(layout: _Layout, el: ET.Element | None, count: int, what: str) -> tuple[NDArray, NDArray]:
    """(connectivity, start of each cell and one past the end) of a Verts/Lines/... section."""
    if count == 0:
        return np.empty(0, np.int64), np.zeros(1, np.int64)
    arrays = _by_name(el)
    for name in ("connectivity", "offsets"):
        if name not in arrays:
            raise ValueError(f"VTP {what}: {count} cells but no {name} array")
    conn = layout.array(arrays["connectivity"]).astype(np.int64)
    ends = layout.array(arrays["offsets"]).astype(np.int64)
    if len(ends) == count + 1 and ends[0] == 0:
        ends = ends[1:]
    if len(ends) != count:
        raise ValueError(f"VTP {what} offsets: {len(ends)} values for {count} cells")
    bounds = np.concatenate([[0], ends])
    if bounds[-1] != len(conn) or np.any(np.diff(bounds) < 0):
        raise ValueError(f"VTP {what} offsets do not fit the connectivity ({len(conn)} values)")
    return conn, bounds


def _split(kind: str, conn: NDArray, bounds: NDArray) -> list[tuple[str, NDArray, NDArray]]:
    """[(cell type, cells, index of the source cell of each)] for one section."""
    sizes = np.diff(bounds)
    if kind == "Polys":
        out = []
        bad = np.setdiff1d(np.unique(sizes), [3, 4])
        if len(bad):
            raise ValueError(f"VTP polygons of {int(bad[0])} points are not supported (only triangles and quads)")
        for size, name in ((3, "tri3"), (4, "quad4")):
            src = np.flatnonzero(sizes == size)
            if len(src):
                out.append((name, conn[bounds[src][:, None] + np.arange(size)], src))
        return out
    # Verts, Lines, Strips: every cell becomes sizes - (k - 1) cells of k points.
    k = {"Verts": 1, "Lines": 2, "Strips": 3}[kind]
    if np.any(sizes < k):
        raise ValueError(f"VTP {kind}: a cell has fewer than {k} points")
    parts = sizes - (k - 1)
    src = np.repeat(np.arange(len(sizes)), parts)
    local = np.arange(len(src)) - np.repeat(np.cumsum(parts) - parts, parts)  # position within its cell
    first = bounds[:-1][src] + local
    cells = conn[first[:, None] + np.arange(k)]
    name = {"Verts": "vertex", "Lines": "line2", "Strips": "tri3"}[kind]
    if kind == "Strips":
        odd = local % 2 == 1
        cells[odd] = cells[odd][:, [1, 0, 2]]
    return [(name, cells, src)] if len(src) else []


def read(path: str | Path) -> Mesh:
    """Read a VTP file.

    - One block per cell type, in the order vertex, line2, tri3, quad4 (as present).
    - Point and cell data keep their names; integer arrays named ``set:<name>`` (as
      meshferry writes sets) become point or cell sets.
    """
    xml, appended, base64_text = _split_appended(Path(path).read_bytes())
    root = ET.fromstring(xml)
    if root.tag != "VTKFile" or root.get("type") != "PolyData":
        raise ValueError(f"not a VTP file (VTKFile type {root.get('type')!r}, expected 'PolyData')")
    layout = _layout(root, appended, base64_text)
    pieces = root.findall("./PolyData/Piece")
    if not pieces:
        raise ValueError("VTP file has no Piece")

    points: list[NDArray] = []
    point_data: dict[str, list[NDArray]] = {}
    cell_data: dict[str, list[NDArray]] = {}
    produced: dict[str, list[tuple[NDArray, NDArray]]] = {}  # type -> [(cells, global source index)]
    n_points = n_cells = 0
    for piece in pieces:
        n_p = int(piece.get("NumberOfPoints", "0"))
        pts = piece.find("Points/DataArray")
        points.append(layout.shaped(pts, n_p) if pts is not None else np.empty((0, 3)))
        start = n_cells
        for kind in SECTIONS:
            count = int(piece.get(f"NumberOf{kind}", "0"))
            conn, bounds = _section(layout, piece.find(kind), count, kind)
            for name, cells, src in _split(kind, conn, bounds):
                produced.setdefault(name, []).append((cells + n_points, src + start))
            start += count
        n_c = start - n_cells
        for store, section, rows in ((point_data, "PointData", n_p), (cell_data, "CellData", n_c)):
            for name, el in _by_name(piece.find(section)).items():
                store.setdefault(name, []).append(layout.shaped(el, rows))
        n_points += n_p
        n_cells = start

    xyz = np.concatenate(points).astype(np.float64) if points else np.empty((0, 3))
    point_arrays = {k: np.concatenate(v) for k, v in point_data.items() if len(v) == len(pieces)}
    cell_arrays = {k: np.concatenate(v) for k, v in cell_data.items() if len(v) == len(pieces)}
    set_arrays = {k: v for k, v in cell_arrays.items() if _is_set(k, v)}

    blocks: list[CellBlock] = []
    cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
    for name in ("vertex", "line2", "tri3", "quad4"):
        if name not in produced:
            continue
        cells = np.concatenate([c for c, _ in produced[name]])
        src = np.concatenate([s for _, s in produced[name]])
        data = {k: v[src] for k, v in cell_arrays.items() if k not in set_arrays}
        for set_name, mask in set_arrays.items():
            members = np.flatnonzero(mask[src])
            if len(members):
                cell_sets.setdefault(set_name[len(SET_PREFIX) :], {})[len(blocks)] = members
        blocks.append(CellBlock(name, cells, data))

    return Mesh(
        points=xyz,
        blocks=blocks,
        point_data={k: v for k, v in point_arrays.items() if not _is_set(k, v)},
        point_sets={k[len(SET_PREFIX) :]: np.flatnonzero(v) for k, v in point_arrays.items() if _is_set(k, v)},
        cell_sets=cell_sets,
    )
