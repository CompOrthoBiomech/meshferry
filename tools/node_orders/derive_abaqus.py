"""Derive Abaqus node order from gmsh's Abaqus writer; check it against CalculiX's face tables.

    python derive_abaqus.py <CalculiX src dir>     (needs gmsh and meshferry)

Abaqus itself is not available to run, so:
1. gmsh meshes a small model of each element type and writes it as .inp; for every
   element, the slot each node lands in gives the permutation from Gmsh order to Abaqus
   order (the same for all elements, checked), hence Abaqus reference positions from
   meshferry's Gmsh table.
2. CalculiX (which reads Abaqus input and numbers faces as Abaqus does, S1..S6) lists each
   solid face's nodes, outward, midside nodes included (data ifaceq / ifacet / ifacew).
   Those must sit on one face of the reference element, corners in outward order, midside
   nodes at the midpoints of consecutive corners. C3D27 (not in CalculiX) is
   checked against the Abaqus manual (Analysis User's Guide 2016, 28.1.4): node 21 at the
   centroid, 22..27 at the centres of faces S1..S6. No tool here writes C3D5 pyramids, so
   they have no Abaqus order (meshferry refuses them).
Writes derived_abaqus.json: positions per type, the face corner lists, the Abaqus name
gmsh used per type.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import gmsh
import numpy as np

from meshferry.cells import BY_GMSH
from meshferry.node_order import _NODES

HERE = Path(__file__).parent


def build(kind: str, order: int, incomplete: bool) -> None:
    gmsh.clear()
    gmsh.model.add(kind)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", int(incomplete))
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.6)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.6)
    if kind == "prism":
        g = gmsh.model.geo
        p = [g.addPoint(x, y, 0, 0.6) for x, y in ((0, 0), (1, 0), (0, 1))]
        lines = [g.addLine(p[i], p[(i + 1) % 3]) for i in range(3)]
        s = g.addPlaneSurface([g.addCurveLoop(lines)])
        g.extrude([(2, s)], 0, 0, 1, numElements=[2], recombine=True)
        g.synchronize()
    elif kind == "pyramid":  # a hex layer on a tet block: pyramids in between
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.Recombine3DAll", 1)
        gmsh.option.setNumber("Mesh.Recombine3DLevel", 2)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
    else:
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        if kind == "hex":
            for _, t in gmsh.model.getEntities(1):
                gmsh.model.mesh.setTransfiniteCurve(t, 3)
            for _, t in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(t)
                gmsh.model.mesh.setRecombine(2, t)
            for _, t in gmsh.model.getEntities(3):
                gmsh.model.mesh.setTransfiniteVolume(t)
    gmsh.model.mesh.generate(3)
    if order == 2:
        gmsh.model.mesh.setOrder(2)
    gmsh.option.setNumber("Mesh.SaveAll", 1)


def inp_elements(text: str) -> dict[str, list[int]]:
    """Abaqus type -> all numbers of its *Element sections (element id, then node ids)."""
    out: dict[str, list[int]] = {}
    for m in re.finditer(
        r"^\*Element,\s*type=(\w+)[^\n]*\n(.*?)(?=^\*)", text, re.MULTILINE | re.DOTALL | re.IGNORECASE
    ):
        out.setdefault(m.group(1).upper(), []).extend(int(t) for t in re.split(r"[,\s]+", m.group(2)) if t)
    return out


def derive_permutations() -> tuple[dict, dict]:
    positions, names = {}, {}
    runs = [
        ("tet", 1, False),
        ("tet", 2, False),
        ("hex", 1, False),
        ("hex", 2, True),
        ("hex", 2, False),
        ("prism", 1, False),
        ("prism", 2, True),
        ("pyramid", 1, False),
    ]
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    for kind, order, incomplete in runs:
        build(kind, order, incomplete)
        path = HERE / "_probe.inp"
        gmsh.write(str(path))
        text = path.read_text() + "\n*End"
        path.unlink()
        for abaqus, flat in inp_elements(text).items():
            etype = gmsh.model.mesh.getElement(flat[0])[0]  # the first number is an element id
            gmsh_type = BY_GMSH.get(int(etype))
            if gmsh_type is None:
                print(f"skipped {abaqus}: Gmsh type {etype}")
                continue
            rows = np.reshape(flat, (-1, gmsh_type.nodes + 1))
            perms = set()
            for row in rows:
                _, gnodes, _, _ = gmsh.model.mesh.getElement(int(row[0]))
                where = {int(n): i for i, n in enumerate(gnodes)}
                perms.add(tuple(where[int(n)] for n in row[1:]))
            assert len(perms) == 1, (abaqus, perms)
            perm = perms.pop()
            name = gmsh_type.name
            pos = [_NODES["gmsh"][name][i] for i in perm]
            if name in positions:
                assert positions[name] == pos, name
            positions[name] = pos
            names.setdefault(name, []).append(abaqus)
    gmsh.finalize()
    return positions, names


def ccx_faces(src: Path) -> dict[str, list[list[int]]]:
    text = (src / "addimdnodedload.f").read_text()
    faces = {}
    for var, family, width, n_faces in (("ifaceq", "hex", 8, 6), ("ifacet", "tet", 6, 4), ("ifacew", "penta", 8, 5)):
        m = re.search(rf"data\s+{var}\s*/(.*?)/", text, re.DOTALL | re.IGNORECASE)
        assert m, var
        values = [int(v) for v in re.findall(r"-?\d+", m.group(1).replace("&", " "))]
        assert len(values) == width * n_faces, (var, len(values))
        faces[family] = [[v for v in values[i * width : (i + 1) * width] if v] for i in range(n_faces)]
    return faces


def check_faces(positions: dict, faces: dict) -> list[str]:
    """CalculiX face lists against the derived positions; returns problems found."""
    problems = []
    for name, family, corners in (
        ("hex20", "hex", 4),
        ("hex8", "hex", 4),
        ("hex27", "hex", 4),
        ("tet10", "tet", 3),
        ("tet4", "tet", 3),
        ("penta15", "penta", None),
        ("penta6", "penta", None),
    ):
        if name not in positions:
            problems.append(f"{name}: no positions")
            continue
        x = np.array(positions[name], float)
        centre = x[: {"hex": 8, "tet": 4, "penta": 6}[family]].mean(axis=0)
        for s, face in enumerate(faces[family], start=1):
            n_corner = corners or (3 if len(face) in (3, 6) else 4)
            ids = [i - 1 for i in face if i - 1 < len(x)]
            if len(ids) < len(face) and len(ids) != n_corner:
                problems.append(f"{name} S{s}: face nodes beyond the element")
                continue
            c = x[ids[:n_corner]]
            normal = np.cross(c[1] - c[0], c[2] - c[0])
            if np.dot(normal, c.mean(axis=0) - centre) <= 0:
                problems.append(f"{name} S{s}: corners not outward")
            if np.any(np.abs((c - c[0]) @ normal) > 1e-9):
                problems.append(f"{name} S{s}: corners not coplanar")
            for k, mid in enumerate(ids[n_corner:]):
                a, b = c[k], c[(k + 1) % n_corner]
                if not np.allclose(x[mid], (a + b) / 2):
                    problems.append(f"{name} S{s}: node {mid + 1} not mid-edge of corners {k + 1},{k + 2}")
        if name == "hex27":  # Abaqus manual: node 21 at the centroid, 22..27 centres of faces S1..S6
            if not np.allclose(x[20], centre):
                problems.append("hex27: node 21 not at the centroid")
            for s, face in enumerate(faces["hex"], start=1):
                c = x[[i - 1 for i in face[:4]]]
                if not np.allclose(x[20 + s], c.mean(axis=0)):
                    problems.append(f"hex27: node {21 + s} not at the centre of face S{s}")
    return problems


def main(src: str) -> None:
    positions, names = derive_permutations()
    faces = ccx_faces(Path(src))
    problems = check_faces(positions, faces)
    print("types:", {k: names[k] for k in sorted(names)})
    print("problems:", problems or "none")
    corner_faces = {f: [face[: (4 if f == "hex" or (f == "penta" and len(face) in (4, 8)) else 3)] for face in fs]
                    for f, fs in faces.items()}  # fmt: skip
    (HERE / "derived_abaqus.json").write_text(
        json.dumps({"positions": positions, "gmsh_names": names, "faces": corner_faces, "problems": problems}, indent=1)
    )


if __name__ == "__main__":
    main(sys.argv[1])
