"""Read MED files meshferry wrote with MEDCoupling (Salome's MED library) and gmsh, and compare.

    python check_med_writer.py      (needs medcoupling, gmsh and meshferry; run from anywhere)

For every test mesh (the MED, Gmsh, VTU and Abaqus fixtures), meshferry writes MED, then:
- MEDCoupling: coordinates, each type's connectivity (in MED order: meshferry's FEBio
  order converted with the MED table), element and node numbers, node groups, cell groups
  on every level, and fields.
- gmsh (a different, newer MED library): coordinates and every element's nodes in gmsh
  order (less the quadratic cells gmsh drops where a dimension mixes orders).
Each reader runs in its own process: MEDCoupling and gmsh bundle different MED and HDF5
libraries, which crash when loaded together.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from meshferry import abaqus, med, vtu
from meshferry import gmsh as mf_gmsh
from meshferry._ids import point_ids
from meshferry.med._types import MED_TYPES
from meshferry.node_order import reorder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
NORM_NAMES = {
    "vertex": "POINT1", "line2": "SEG2", "line3": "SEG3", "tri3": "TRI3", "tri6": "TRI6", "quad4": "QUAD4",
    "quad8": "QUAD8", "quad9": "QUAD9", "tet4": "TETRA4", "tet10": "TETRA10", "pyra5": "PYRA5",
    "penta6": "PENTA6", "penta15": "PENTA15", "hex8": "HEXA8", "hex20": "HEXA20", "hex27": "HEXA27",
}  # fmt: skip


def meshes():
    for p in sorted((DATA / "med").glob("*.med")):
        yield p.name, med.read(p)
    for p in sorted((DATA / "gmsh").glob("*.msh")):
        try:
            yield p.name, mf_gmsh.read(p)
        except ValueError:
            continue
    for p in sorted((DATA / "vtu").glob("*.vtu")):
        try:
            yield p.name, vtu.read(p)
        except ValueError:  # an LZ4-compressed file: not supported
            continue
    for p in sorted((DATA / "abaqus").glob("*.inp")):
        yield p.name, abaqus.read(p)


def expected_by_type(mesh):
    """meshferry type -> (cells in MED order, ids, indices of (block, cell))."""
    out = {}
    for i, b in enumerate(mesh.blocks):
        cells, ids, where = out.setdefault(b.type, ([], [], []))
        cells.append(reorder(b.cells, b.type, "febio", "med"))
        ids.append(b.cell_data.get("id"))
        where += [(i, k) for k in range(len(b))]
    return {t: (np.concatenate(c), ids, w) for t, (c, ids, w) in out.items()}


def check_medcoupling(mesh, path: Path) -> list[str]:
    import medcoupling as mc

    norm = {name: getattr(mc, "NORM_" + n) for name, n in NORM_NAMES.items()}
    bad = []
    m = mc.MEDFileUMesh(str(path))
    coords = m.getCoords().toNumPyArray().reshape(len(mesh.points), -1)
    if not np.array_equal(coords, mesh.points):
        bad.append("coordinates")
    nums = m.getNumberFieldAtLevel(1)
    if "id" in mesh.point_data and (nums is None or nums.toNumPyArray().tolist() != point_ids(mesh, True).tolist()):
        bad.append("node numbers")
    by_type = expected_by_type(mesh)
    position = {}  # (block, cell) -> (level, index within level)
    for level in m.getNonEmptyLevels():
        lm = m.getMeshAtLevel(level)
        start = 0
        for part in lm.splitByType():
            t = part.getTypeOfCell(0)
            name = next(k for k, v in norm.items() if v == t)
            got = np.array([part.getNodeIdsOfCell(i) for i in range(part.getNumberOfCells())])
            cells, ids, where = by_type.pop(name)
            if not np.array_equal(got, cells):
                bad.append(f"{name} connectivity")
            for j, w in enumerate(where):
                position[w] = (level, start + j)
            start += part.getNumberOfCells()
    if by_type:
        bad.append(f"types MEDCoupling does not see: {sorted(by_type)}")
    for name, ids in mesh.point_sets.items():
        if sorted(m.getNodeGroupArr(name).toNumPyArray().tolist()) != sorted(ids.tolist()):
            bad.append(f"node group {name}")
    for name, members in mesh.cell_sets.items():
        want: dict[int, list[int]] = {}
        for b, idx in members.items():
            for k in idx.tolist():
                level, i = position[(b, k)]
                want.setdefault(level, []).append(i)
        got = {lv: sorted(m.getGroupArr(lv, name).toNumPyArray().tolist()) for lv in m.getGrpNonEmptyLevels(name)}
        if got != {lv: sorted(v) for lv, v in want.items()}:
            bad.append(f"cell group {name}")
    fields = mc.MEDFileFields(str(path)) if mesh.point_data.keys() - {"id"} else None
    for key, values in mesh.point_data.items():
        if key == "id" or fields is None:
            continue
        f = fields[key][0]
        arr = f.getUndergroundDataArray().toNumPyArray()
        if not np.array_equal(
            arr.reshape(len(values), -1), np.asarray(values, dtype=arr.dtype).reshape(len(values), -1)
        ):
            bad.append(f"field {key}")
    return bad


LINEAR = {"vertex", "line2", "tri3", "quad4", "tet4", "pyra5", "penta6", "hex8"}


def gmsh_keeps(blocks):
    """gmsh's MED reader keeps one element order per dimension: where a dimension has
    linear and quadratic cells, it silently drops the quadratic ones (gmsh 5.0)."""
    linear_dims = {b.dimension for b in blocks if b.type in LINEAR}
    return [b for b in blocks if b.type in LINEAR or b.dimension not in linear_dims]


def check_gmsh(mesh, path: Path) -> list[str]:
    import gmsh

    bad = []
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.open(str(path))
        tags, coords, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        if not np.allclose(coords.reshape(-1, 3)[order][:, : mesh.points.shape[1]], mesh.points, rtol=0, atol=0):
            bad.append("gmsh coordinates")
        got: dict[str, list] = {}
        for t, _, nodes in zip(*gmsh.model.mesh.getElements(), strict=True):
            name = gmsh.model.mesh.getElementProperties(t)[0]
            k = gmsh.model.mesh.getElementProperties(t)[3]
            index = np.searchsorted(tags[order], nodes)  # gmsh's tags are MED's node numbers
            got[name] = index.reshape(-1, k).tolist()
        blocks = gmsh_keeps(mesh.blocks)
        want_total = sum(len(b) for b in blocks)
        if sum(len(v) for v in got.values()) != want_total:
            seen = {k: len(v) for k, v in got.items()}
            bad.append(f"gmsh sees {sum(seen.values())} elements, not {want_total}: {seen}")
        want = {}
        for b in blocks:
            want.setdefault(b.type, []).extend(reorder(b.cells, b.type, "febio", "gmsh").tolist())
        flat_got = sorted(map(tuple, (r for v in got.values() for r in v)))
        flat_want = sorted(map(tuple, (r for v in want.values() for r in v)))
        if flat_got != flat_want:
            bad.append("gmsh element nodes")
    except Exception as e:  # noqa: BLE001
        bad.append(f"gmsh: {e}")
    finally:
        gmsh.finalize()
    return bad


def run(reader: str) -> int:
    check = {"medcoupling": check_medcoupling, "gmsh": check_gmsh}[reader]
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in meshes():
            if not mesh.blocks:
                continue  # nothing to check
            out = Path(tmp) / f"{name}.med"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med.write(out, mesh)
            bad = check(mesh, out)
            if reader == "gmsh" and len(gmsh_keeps(mesh.blocks)) < len(mesh.blocks):
                note = " (gmsh drops mixed-order quadratic cells)"
            else:
                note = ""
            types = sorted({MED_TYPES[b.type][0] for b in mesh.blocks})
            print(f"{'OK  ' if not bad else 'FAIL'} {reader:11} {name} {types} {'; '.join(bad)}{note}", flush=True)
            failures += bool(bad)
    print(f"{reader}: {failures} failure(s)", flush=True)
    return 1 if failures else 0


def main() -> int:
    if len(sys.argv) > 1:
        return run(sys.argv[1])
    codes = [subprocess.call([sys.executable, __file__, reader]) for reader in ("medcoupling", "gmsh")]
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
