"""Open VTU files meshferry wrote in VTK itself and check VTK sees what meshferry meant.

    python check_vtu_writer.py      (needs vtk and meshferry; run from anywhere)

Writes the VTU and Gmsh test meshes, and one built by hand, in every encoding and
compression, reads each with vtkXMLUnstructuredGridReader and compares points, cells
(type and points, VTK node order) and point and cell data with the mesh written.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import vtk
from vtkmodules.util import numpy_support as ns

from meshferry import gmsh, vtu
from meshferry.node_order import reorder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_gmsh_write import scratch_mesh

ENCODINGS = [("binary", "zlib"), ("binary", "lzma"), ("binary", None), ("appended", "zlib"), ("appended", None)]
ENCODINGS += [("appended", "lzma"), ("ascii", None)]


def vtk_view(path: Path) -> dict:
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    g = reader.GetOutput()
    cells = []
    for c in range(g.GetNumberOfCells()):
        ids = g.GetCell(c).GetPointIds()
        cells.append((g.GetCellType(c), tuple(ids.GetId(k) for k in range(ids.GetNumberOfIds()))))

    def arrays(data, n):
        return {
            data.GetArrayName(i): ns.vtk_to_numpy(data.GetArray(i)).reshape(n, -1)
            for i in range(data.GetNumberOfArrays())
        }

    return {
        "points": ns.vtk_to_numpy(g.GetPoints().GetData()) if g.GetPoints() else np.empty((0, 3)),
        "cells": cells,
        "point_data": arrays(g.GetPointData(), g.GetNumberOfPoints()),
        "cell_data": arrays(g.GetCellData(), g.GetNumberOfCells()),
    }


def mesh_view(mesh) -> dict:
    cells = []
    for b in mesh.blocks:
        conn = reorder(b.cells, b.type, "febio", "vtk") if b.dimension else b.cells
        cells += [(b.cell_type.vtk, tuple(row)) for row in conn.tolist()]
    points = mesh.points if mesh.points.shape[1] == 3 else np.column_stack([mesh.points, np.zeros(len(mesh.points))])
    n = len(points)
    point_data = {k: np.asarray(v).reshape(n, -1) for k, v in mesh.point_data.items()}
    for name, ids in mesh.point_sets.items():
        point_data["set:" + name] = np.isin(np.arange(n), ids).astype(np.uint8).reshape(n, 1)
    n_cells = len(cells)
    cell_data = {}
    for k in dict.fromkeys(k for b in mesh.blocks for k in b.cell_data):
        cell_data[k] = np.concatenate([np.asarray(b.cell_data[k]).reshape(len(b), -1) for b in mesh.blocks])
    starts = np.cumsum([0, *(len(b) for b in mesh.blocks)])
    for name, members in mesh.cell_sets.items():
        mask = np.zeros((n_cells, 1), np.uint8)
        for b, ids in members.items():
            mask[starts[b] + np.asarray(ids)] = 1
        cell_data["set:" + name] = mask
    return {"points": points, "cells": cells, "point_data": point_data, "cell_data": cell_data}


def same(a: dict, b: dict) -> list[str]:
    bad = []
    if not np.array_equal(a["points"], b["points"]):
        bad.append("points")
    if a["cells"] != b["cells"]:
        bad.append("cells")
    for part in ("point_data", "cell_data"):
        if a[part].keys() != b[part].keys():
            bad.append(f"{part} names {sorted(a[part])} vs {sorted(b[part])}")
            continue
        bad += [f"{part} {k}" for k in a[part] if not np.array_equal(a[part][k], b[part][k])]
    return bad


def main() -> int:
    meshes = {"vtu_mixed": vtu.read(ROOT / "tests/data/vtu/mixed_binary.vtu"), "scratch": scratch_mesh()}
    meshes |= {p.stem: gmsh.read(p) for p in sorted((ROOT / "tests/data/gmsh").glob("*.msh"))}
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in meshes.items():
            want = mesh_view(mesh)
            for encoding, compression in ENCODINGS:
                out = Path(tmp) / f"{name}_{encoding}_{compression}.vtu"
                vtu.write(out, mesh, encoding=encoding, compression=compression)
                bad = same(vtk_view(out), want)
                print(f"{out.name}: {'ok' if not bad else 'DIFFERENT: ' + ', '.join(bad)}")
                failures += bool(bad)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
