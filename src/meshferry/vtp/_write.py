"""VTP (VTK XML PolyData) writer: the surface, line and vertex cells of a mesh."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..mesh import Mesh
from ..vtu._write import _COMPRESSORS, _add_set, _cell_arrays, _vtk_array, _Writer

#: meshferry type -> the PolyData section that holds it.
SECTION = {"vertex": "Verts", "line2": "Lines", "tri3": "Polys", "quad4": "Polys"}


def write(
    path: str | Path,
    mesh: Mesh,
    *,
    encoding: Literal["binary", "appended", "ascii"] = "binary",
    compression: Literal["zlib", "lzma"] | None = "zlib",
) -> None:
    """Write `mesh` as a VTP file.

    PolyData holds vertex, line2, tri3 and quad4 cells; any other block is an error
    (decision 2: nothing is dropped or converted silently). Cells are stored section by
    section (Verts, Lines, Polys), each in block order, so reading the file back gives one
    block per type in that order. Data and sets are written as in `meshferry.vtu.write`:
    cell data on some blocks only is filled (NaN, -1 or 0), sets become UInt8 arrays
    ``set:<name>``. `encoding` and `compression` as there.
    """
    if encoding not in ("binary", "appended", "ascii"):
        raise ValueError(f"encoding {encoding!r}: use 'binary', 'appended' or 'ascii'")
    if compression is not None and compression not in _COMPRESSORS:
        raise ValueError(f"compression {compression!r}: use 'zlib', 'lzma' or None")
    for b in mesh.blocks:
        if b.type not in SECTION:
            raise ValueError(
                f"VTP holds vertex, line2, tri3 and quad4 cells, not {b.type}; "
                "write only the surface blocks (or use VTU for the whole mesh)"
            )
    w = _Writer(encoding, None if encoding == "ascii" else compression)

    points = mesh.points
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    n_points = len(points)
    starts = np.cumsum([0, *(len(b) for b in mesh.blocks)])

    # Cell order in the file: the blocks of each section, section by section.
    order = [i for s in ("Verts", "Lines", "Polys") for i, b in enumerate(mesh.blocks) if SECTION[b.type] == s]
    perm = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in order]) if order else np.empty(0, np.int64)
    n_cells = len(perm)

    point_arrays = dict(mesh.point_data)
    for name, ids in mesh.point_sets.items():
        _add_set(point_arrays, name, ids, n_points, "point")
    cell_arrays = _cell_arrays(mesh)
    for name, members in mesh.cell_sets.items():
        ids = np.concatenate([starts[b] + np.asarray(i, dtype=np.int64) for b, i in members.items()] or [[]])
        _add_set(cell_arrays, name, ids.astype(np.int64), int(starts[-1]), "cell")
    cell_arrays = {k: np.asarray(v)[perm] for k, v in cell_arrays.items()}

    i4 = "        "
    counts = {s: sum(len(b) for b in mesh.blocks if SECTION[b.type] == s) for s in ("Verts", "Lines", "Polys")}
    piece = (
        f'    <Piece NumberOfPoints="{n_points}" NumberOfVerts="{counts["Verts"]}" '
        f'NumberOfLines="{counts["Lines"]}" NumberOfStrips="0" NumberOfPolys="{counts["Polys"]}">\n'
    )
    body = [piece]
    for section, arrays, rows in (("PointData", point_arrays, n_points), ("CellData", cell_arrays, n_cells)):
        if arrays:
            body.append(f"      <{section}>\n")
            for name, values in arrays.items():
                body.append(w.data_array(name, *_vtk_array(name, values, rows), i4))
            body.append(f"      </{section}>\n")
    body.append("      <Points>\n")
    body.append(w.data_array("Points", "Float64", np.ascontiguousarray(points, "<f8"), 3, i4))
    body.append("      </Points>\n")
    for section in ("Verts", "Lines", "Strips", "Polys"):
        blocks = [mesh.blocks[i] for i in order if SECTION[mesh.blocks[i].type] == section]
        conn = _connectivity(blocks)
        body.append(f"      <{section}>\n")
        body.append(w.data_array("connectivity", "Int64", conn[0], 1, i4))
        body.append(w.data_array("offsets", "Int64", conn[1], 1, i4))
        body.append(f"      </{section}>\n")
    body.append("    </Piece>\n  </PolyData>\n")

    compressor = f' compressor="{w.compressor[0]}"' if w.compressor else ""
    head = (
        '<?xml version="1.0"?>\n'
        f'<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64"{compressor}>\n'
        "  <PolyData>\n"
    )
    out = [head.encode(), "".join(body).encode()]
    if w.appended:
        out += [b'  <AppendedData encoding="raw">\n   _', *w.appended, b"\n  </AppendedData>\n"]
    out.append(b"</VTKFile>\n")
    Path(path).write_bytes(b"".join(out))


def _connectivity(blocks: list) -> tuple[NDArray, NDArray]:
    """(connectivity, offsets) of the cells of `blocks`, little-endian Int64.

    vertex, line2, tri3 and quad4 have the same node order in VTK and FEBio."""
    if not blocks:
        return np.empty(0, "<i8"), np.empty(0, "<i8")
    conn = np.concatenate([b.cells.ravel() for b in blocks]).astype("<i8")
    sizes = np.concatenate([np.full(len(b), b.cell_type.nodes) for b in blocks])
    return conn, np.cumsum(sizes, dtype=np.int64).astype("<i8")
