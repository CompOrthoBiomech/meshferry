"""Derive VTK and Gmsh reference node positions and compare them with FEBio's.

    python derive.py      (needs vtk, gmsh and meshio; reads febio_nodes.txt)

Writes derived.json: per cell type, the FEBio and VTK node positions in a common frame
([0, 1] boxes, unit simplices, wedge axis 0..1, pyramid base [0, 1]^2 with apex
(0.5, 0.5, 1)), the VTK -> FEBio and Gmsh -> VTK permutations, and meshio's Gmsh -> VTK
permutation as an independent check.
"""

import itertools
import json
import pathlib

import gmsh
import numpy as np
import vtk
from meshio.gmsh.common import _gmsh_to_meshio_order

HERE = pathlib.Path(__file__).parent

# meshferry name: (FEBio class, VTK class, Gmsh element type, meshio name, family)
TYPES = {
    "line2": ("FELine2_", vtk.vtkLine, 1, "line", "line"),
    "line3": ("FEBeam3_", vtk.vtkQuadraticEdge, 8, "line3", "line"),
    "tri3": ("FETri3", vtk.vtkTriangle, 2, "triangle", "tri"),
    "tri6": ("FETri6", vtk.vtkQuadraticTriangle, 9, "triangle6", "tri"),
    "quad4": ("FEQuad4", vtk.vtkQuad, 3, "quad", "quad"),
    "quad8": ("FEQuad8", vtk.vtkQuadraticQuad, 16, "quad8", "quad"),
    "quad9": ("FEQuad9", vtk.vtkBiQuadraticQuad, 10, "quad9", "quad"),
    "tet4": ("FETet4", vtk.vtkTetra, 4, "tetra", "tet"),
    "tet10": ("FETet10", vtk.vtkQuadraticTetra, 11, "tetra10", "tet"),
    "pyra5": ("FEPyra5", vtk.vtkPyramid, 7, "pyramid", "pyra"),
    "penta6": ("FEPenta6", vtk.vtkWedge, 6, "wedge", "penta"),
    "penta15": ("FEPenta15", vtk.vtkQuadraticWedge, 18, "wedge15", "penta"),
    "hex8": ("FEHex8", vtk.vtkHexahedron, 5, "hexahedron", "hex"),
    "hex20": ("FEHex20", vtk.vtkQuadraticHexahedron, 17, "hexahedron20", "hex"),
    "hex27": ("FEHex27", vtk.vtkTriQuadraticHexahedron, 12, "hexahedron27", "hex"),
}
LATTICE = [0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1]


def febio_nodes() -> dict[str, dict[int, tuple[float, ...]]]:
    nodes: dict[str, dict[int, tuple[float, ...]]] = {}
    with open(HERE / "febio_nodes.txt") as f:
        for line in f:
            name, i, *x = line.split()
            nodes.setdefault(name, {}).setdefault(int(i), tuple(float(v) for v in x))
    nodes["FEPyra5"][4] = (0.0, 0.0, 1.0)  # apex: shape function 4 is 1 for any (r, s) at t = 1
    return nodes


def from_minus_one_to_one(family: str, x: tuple[float, ...], w_is_zero_one: bool) -> tuple[float, float, float]:
    """FEBio's and Gmsh's reference elements -> the common frame."""
    r, s, t = (list(x) + [0.0, 0.0, 0.0])[:3]
    if family == "line":
        return ((r + 1) / 2, 0.0, 0.0)
    if family in ("hex", "quad"):
        return ((r + 1) / 2, (s + 1) / 2, (t + 1) / 2 if family == "hex" else 0.0)
    if family == "penta":
        return (r, s, (t + 1) / 2)
    if family == "pyra":
        return ((r + 1) / 2, (s + 1) / 2, t if w_is_zero_one else (t + 1) / 2)
    return (r, s, t)


def vtk_positions(cls, family: str) -> list[tuple[float, float, float]]:
    cell = cls()
    n = cell.GetNumberOfPoints()
    found: dict[int, tuple[float, float, float]] = {}
    for pc in itertools.product(LATTICE, repeat=3):
        if (family in ("tri", "quad") and pc[2] != 0) or (family == "line" and pc[1:] != (0, 0)):
            continue
        w = [0.0] * n
        cell.InterpolateFunctions(list(pc), w)
        w = np.array(w)
        for i in np.flatnonzero(np.isclose(w, 1)):
            if np.allclose(np.delete(w, i), 0):
                found.setdefault(int(i), pc)
    if family == "pyra":
        found[4] = (0.5, 0.5, 1.0)
    return [found[i] for i in range(n)]


def match(a, b) -> list[int]:
    """perm with a[i] == b[perm[i]]."""
    return [next(j for j, y in enumerate(b) if np.allclose(x, y)) for x in a]


def main() -> None:
    feb = febio_nodes()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    out = {}
    for name, (fcls, vcls, gid, mname, family) in TYPES.items():
        f = [from_minus_one_to_one(family, feb[fcls][i], w_is_zero_one=False) for i in range(len(feb[fcls]))]
        v = vtk_positions(vcls, family)
        _, dim, _, n, local, _ = gmsh.model.mesh.getElementProperties(gid)
        g = [from_minus_one_to_one(family, tuple(p), w_is_zero_one=True) for p in np.reshape(local, (n, dim))]
        out[name] = {
            "vtk_to_febio": match(f, v),
            "gmsh_to_vtk": match(v, g),
            "meshio_gmsh_to_vtk": [int(i) for i in _gmsh_to_meshio_order(mname, np.arange(n)[None, :])[0]],
            "febio_nodes": f,
            "vtk_nodes": [list(p) for p in v],
        }
    gmsh.finalize()
    (HERE / "derived.json").write_text(json.dumps(out, indent=1))
    differ = {k: r["vtk_to_febio"] for k, r in out.items() if r["vtk_to_febio"] != list(range(len(r["vtk_to_febio"])))}
    print("VTK -> FEBio, where not the identity:", differ)
    print("Gmsh -> VTK agrees with meshio:", all(r["gmsh_to_vtk"] == r["meshio_gmsh_to_vtk"] for r in out.values()))


if __name__ == "__main__":
    main()
