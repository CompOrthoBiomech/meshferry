"""Read STL, PLY, OBJ and VTP files meshferry wrote with VTK's readers, and compare.

    python check_surface_writers.py      (needs vtk and meshferry; run from anywhere)

Surfaces: the surface fixtures, and the surface (vertex, line2, tri3, quad4) blocks of the
Gmsh, VTU, Abaqus and MED fixtures. Each format gets the blocks it can hold (STL: tri3;
PLY: tri3, quad4; OBJ and VTP: all four). VTK must see every cell with the same corner
coordinates in the same order, and for PLY and VTP the same points and point data. STL
stores float32; meshferry's PLY stores doubles, but vtkPLYReader keeps points as float32,
so both are compared to float32 precision.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

import meshferry as mf
from meshferry import abaqus, med, obj, ply, stl, vtp, vtu
from meshferry import gmsh as mf_gmsh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
VTK_TYPES = {vtk.VTK_VERTEX: "vertex", vtk.VTK_LINE: "line2", vtk.VTK_TRIANGLE: "tri3", vtk.VTK_QUAD: "quad4"}
HOLDS = {
    "stl": {"tri3"},
    "ply": {"tri3", "quad4"},
    "obj": {"vertex", "line2", "tri3", "quad4"},
    "vtp": {"vertex", "line2", "tri3", "quad4"},
}
READERS = {"stl": vtk.vtkSTLReader, "ply": vtk.vtkPLYReader, "obj": vtk.vtkOBJReader, "vtp": vtk.vtkXMLPolyDataReader}
WRITERS = {"stl": stl.write, "ply": ply.write, "obj": obj.write, "vtp": vtp.write}


def sources():
    for p in sorted((DATA / "surface").iterdir()):
        if p.suffix in (".stl", ".ply", ".obj", ".vtp"):
            yield p.name, {".stl": stl, ".ply": ply, ".obj": obj, ".vtp": vtp}[p.suffix].read(p)
    readers = [("gmsh", "*.msh", mf_gmsh.read), ("vtu", "*.vtu", vtu.read), ("abaqus", "*.inp", abaqus.read)]
    readers.append(("med", "*.med", med.read))
    for folder, pattern, read in readers:
        for p in sorted((DATA / folder).glob(pattern)):
            try:
                yield p.name, read(p)
            except ValueError:
                continue


def subset(mesh: mf.Mesh, fmt: str) -> mf.Mesh | None:
    """The blocks `fmt` can hold, with their data and sets."""
    keep = [i for i, b in enumerate(mesh.blocks) if b.type in HOLDS[fmt]]
    if not keep:
        return None
    new = {old: k for k, old in enumerate(keep)}
    sets = {}
    for name, members in mesh.cell_sets.items():
        m = {new[b]: ids for b, ids in members.items() if b in new}
        if m and fmt != "obj" or (m and not any(c.isspace() for c in name)):
            sets[name] = m
    return mf.Mesh(mesh.points, [mesh.blocks[i] for i in keep], mesh.point_data, mesh.point_sets, sets)


def vtk_cells(pd) -> dict[str, list]:
    pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64) if pd.GetPoints() else np.empty((0, 3))
    out: dict[str, list] = {}
    for i in range(pd.GetNumberOfCells()):
        c = pd.GetCell(i)
        ids = [c.GetPointIds().GetId(j) for j in range(c.GetNumberOfPoints())]
        out.setdefault(VTK_TYPES.get(c.GetCellType(), str(c.GetCellType())), []).append(pts[ids])
    return out


def check(fmt: str, mesh: mf.Mesh, path: Path) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        WRITERS[fmt](path, mesh)
    r = READERS[fmt]()
    r.SetFileName(str(path))
    r.Update()
    pd = r.GetOutput()
    got = vtk_cells(pd)
    pts = mesh.points if mesh.points.shape[1] == 3 else np.column_stack([mesh.points, np.zeros(len(mesh.points))])
    bad = []
    for name in ("vertex", "line2", "tri3", "quad4"):
        want = [pts[c] for b in mesh.blocks if b.type == name for c in b.cells]
        have = got.pop(name, [])
        if len(want) != len(have):
            bad.append(f"{name}: VTK sees {len(have)}, not {len(want)}")
            continue
        tol = 1e-6 * max(1.0, float(np.abs(pts).max(initial=0))) if fmt in ("stl", "ply") else 0
        if want and not np.allclose(np.array(have), np.array(want), rtol=0, atol=tol):
            bad.append(f"{name} corners")
    if got:
        bad.append(f"unexpected VTK cells: {sorted(got)}")
    if fmt in ("ply", "vtp"):
        tol = 1e-6 * max(1.0, float(np.abs(pts).max(initial=0))) if fmt == "ply" else 0
        if not np.allclose(vtk_to_numpy(pd.GetPoints().GetData()), pts, rtol=0, atol=tol):
            bad.append("points")
        for key, values in mesh.point_data.items():
            arr = pd.GetPointData().GetArray(key)
            if fmt == "ply" and np.asarray(values).ndim > 1:
                continue  # PLY: (n, k) data are k properties; vtkPLYReader keeps only its known ones
            if fmt == "ply" and arr is None:
                continue
            if arr is None or not np.array_equal(
                vtk_to_numpy(arr).reshape(len(pts), -1), np.asarray(values).reshape(len(pts), -1)
            ):
                bad.append(f"point data {key}")
    return bad


def main() -> int:
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in sources():
            for fmt in HOLDS:
                part = subset(mesh, fmt)
                if part is None:
                    continue
                bad = check(fmt, part, Path(tmp) / f"out.{fmt}")
                types = sorted({b.type for b in part.blocks})
                print(f"{'OK  ' if not bad else 'FAIL'} {fmt} {name} {types} {'; '.join(bad)}", flush=True)
                failures += bool(bad)
    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
