"""Open files meshferry wrote in gmsh itself and check gmsh sees what meshferry meant.

    python check_gmsh_writer.py      (needs gmsh and meshferry; run from anywhere)

For each test fixture (and a mesh built by hand, from tests/test_gmsh_write.py), writes
ASCII and binary files and compares gmsh's view of each (nodes, elements with their node
tags in Gmsh order, physical groups) with:
- meshferry's view of the same file, converted to Gmsh conventions; and
- for fixtures, gmsh's view of the original file gmsh wrote.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import gmsh as gmsh_api
import numpy as np

from meshferry import gmsh
from meshferry.node_order import reorder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "gmsh"
sys.path.insert(0, str(ROOT / "tests"))
from test_gmsh_write import scratch_mesh


def gmsh_view(path: Path) -> dict:
    gmsh_api.initialize()
    gmsh_api.option.setNumber("General.Terminal", 0)
    gmsh_api.open(str(path))
    tags, coords, _ = gmsh_api.model.mesh.getNodes()
    view: dict = {"nodes": dict(zip(tags.tolist(), map(tuple, coords.reshape(-1, 3).tolist()), strict=True))}
    elements: dict = {}
    for etype, etags, enodes in zip(*gmsh_api.model.mesh.getElements(), strict=True):
        k = len(enodes) // len(etags)
        rows = np.reshape(enodes, (-1, k)).tolist()
        elements.setdefault(int(etype), {}).update(zip(etags.tolist(), map(tuple, rows), strict=True))
    view["elements"] = elements
    groups: dict = {}
    for dim, tag in gmsh_api.model.getPhysicalGroups():
        name = gmsh_api.model.getPhysicalName(dim, tag) or f"physical_{dim}_{tag}"
        members: set[int] = set()
        for entity in gmsh_api.model.getEntitiesForPhysicalGroup(dim, tag):
            for et in gmsh_api.model.mesh.getElements(dim, int(entity))[1]:
                members |= set(et.tolist())
        groups[(dim, name)] = members
    view["groups"] = groups
    gmsh_api.finalize()
    return view


def meshferry_view(path: Path) -> dict:
    mesh = gmsh.read(path)
    ids = mesh.point_data["id"]
    view: dict = {"nodes": dict(zip(ids.tolist(), map(tuple, mesh.points.tolist()), strict=True))}
    elements: dict = {}
    for b in mesh.blocks:
        cells = reorder(b.cells, b.type, "febio", "gmsh") if b.dimension > 0 else b.cells
        rows = ids[cells].tolist()
        elements.setdefault(b.cell_type.gmsh, {}).update(zip(b.cell_data["id"].tolist(), map(tuple, rows), strict=True))
    view["elements"] = elements
    groups: dict = {}
    for name, members in mesh.cell_sets.items():
        for b, idx in members.items():
            key = (mesh.blocks[b].dimension, name)
            groups.setdefault(key, set()).update(mesh.blocks[b].cell_data["id"][idx].tolist())
    view["groups"] = groups
    return view


def compare(label: str, got: dict, want: dict, used_nodes_only: bool = False) -> bool:
    ok = True
    if used_nodes_only:  # gmsh writes nodes of entities not saved; compare those in elements
        used = {n for es in want["elements"].values() for row in es.values() for n in row}
        want = {**want, "nodes": {t: x for t, x in want["nodes"].items() if t in used}}
        got = {**got, "nodes": {t: x for t, x in got["nodes"].items() if t in used}}
    for part in ("nodes", "elements", "groups"):
        if got[part] != want[part]:
            print(f"  {label}: {part} differ")
            ok = False
    return ok


def main() -> int:
    meshes = {p.stem: gmsh.read(p) for p in sorted(DATA.glob("*.msh"))}
    meshes["scratch"] = scratch_mesh()
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in meshes.items():
            for binary in (False, True):
                out = Path(tmp) / f"{name}_{'bin' if binary else 'ascii'}.msh"
                gmsh.write(out, mesh, binary=binary)
                seen = gmsh_view(out)
                ok = compare("gmsh vs meshferry", seen, meshferry_view(out))
                if name != "scratch":
                    ok &= compare("gmsh: written vs original", seen, gmsh_view(DATA / f"{name}.msh"), True)
                print(f"{out.name}: {'ok' if ok else 'DIFFERENT'}")
                failures += not ok
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
