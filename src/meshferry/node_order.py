"""Node order of each cell type in each format, and the permutations between them.

meshferry stores connectivity in **FEBio node order** (the order FEBio's shape functions
number the nodes). Other formats differ only for some higher-order cells:

- VTK:    hex27 (the four side-face centre nodes).
- Gmsh:   tet10, penta15, hex20, hex27.
- Abaqus: line3 (the midpoint is node 2), hex27 (node 21 is the centroid, 22..27 the
  face centres in face order S1..S6). No pyra5 (no tool to derive C3D5 from).
- MED:    every 3D cell: MED numbers the bottom face the other way round (tet, pyramid,
  penta, hex), and the edge midpoints follow. Lines and 2D cells match FEBio.

Rather than hand-written permutation lists, each format's reference node positions are
stored and the permutations are computed from them, so a wrong entry shows up as a
position mismatch. The tables are derived, not typed in (tools/node_orders/):

- FEBio: FEBio's own ``shape_fnc`` code (FECore/FESolidElementShape.cpp,
  FESurfaceElementShape.cpp), compiled; node i is where shape function i is 1 and the
  others 0.
- VTK:   ``vtkCell.InterpolateFunctions`` the same way.
- Gmsh:  ``gmsh.model.mesh.getElementProperties`` (local node coordinates); agrees with
  the Gmsh reference manual and with meshio's Gmsh conversion for every type.
- Abaqus: gmsh's Abaqus .inp writer (which Gmsh node lands in which Abaqus slot), checked
  against CalculiX's face tables (every face's nodes outward, midside nodes at edge
  midpoints) and, for C3D27, the Abaqus manual.
- MED:   gmsh's MED writer the same way, checked with MEDCoupling's own cell models
  (positive volume, no cell flagged as badly oriented, every edge's midside node at its
  midpoint).

Positions are in one common frame and doubled so they are integers: boxes span 0..2
(FEBio's and Gmsh's -1..1, VTK's 0..1), simplices have their corners at 0 and 2, the
penta (wedge) axis runs 0..2 and the pyramid apex is (1, 1, 2).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray

from .cells import cell_type

#: The order meshferry stores connectivity in.
INTERNAL = "febio"

# fmt: off
_NODES: dict[str, dict[str, tuple[tuple[int, int, int], ...]]] = {
    "febio": {
        "line2": ((0, 0, 0), (2, 0, 0)),
        "line3": ((0, 0, 0), (2, 0, 0), (1, 0, 0)),
        "tri3": ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
        "tri6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        "quad4": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
        "quad8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)),
        "quad9": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0)),
        "tet4": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)),
        "tet10": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)),
        "pyra5": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 1, 2)),
        "penta6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2)),
        "penta15": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 2), (1, 1, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (0, 2, 1)),
        "hex8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)),
        "hex20": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)),
        "hex27": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1), (1, 0, 1), (2, 1, 1), (1, 2, 1), (0, 1, 1), (1, 1, 0), (1, 1, 2), (1, 1, 1)),
    },
    "vtk": {
        "line2": ((0, 0, 0), (2, 0, 0)),
        "line3": ((0, 0, 0), (2, 0, 0), (1, 0, 0)),
        "tri3": ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
        "tri6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        "quad4": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
        "quad8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)),
        "quad9": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0)),
        "tet4": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)),
        "tet10": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)),
        "pyra5": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 1, 2)),
        "penta6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2)),
        "penta15": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 2), (1, 1, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (0, 2, 1)),
        "hex8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)),
        "hex20": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)),
        "hex27": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1), (0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2), (1, 1, 1)),
    },
    "gmsh": {
        "line2": ((0, 0, 0), (2, 0, 0)),
        "line3": ((0, 0, 0), (2, 0, 0), (1, 0, 0)),
        "tri3": ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
        "tri6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        "quad4": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
        "quad8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)),
        "quad9": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0)),
        "tet4": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)),
        "tet10": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1)),
        "pyra5": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 1, 2)),
        "penta6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2)),
        "penta15": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2), (1, 1, 2)),
        "hex8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)),
        "hex20": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 1, 0), (2, 0, 1), (1, 2, 0), (2, 2, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2), (2, 1, 2), (1, 2, 2)),
        "hex27": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 1, 0), (2, 0, 1), (1, 2, 0), (2, 2, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2), (2, 1, 2), (1, 2, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 1, 1)),
    },
    "abaqus": {
        "line2": ((0, 0, 0), (2, 0, 0)),
        "line3": ((0, 0, 0), (1, 0, 0), (2, 0, 0)),
        "tri3": ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
        "tri6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        "quad4": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
        "quad8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)),
        "quad9": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0)),
        "tet4": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)),
        "tet10": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)),
        "penta6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2)),
        "penta15": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (0, 2, 2), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 2), (1, 1, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (0, 2, 1)),
        "hex8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)),
        "hex20": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)),
        "hex27": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1), (1, 1, 1), (1, 1, 0), (1, 1, 2), (1, 0, 1), (2, 1, 1), (1, 2, 1), (0, 1, 1)),
    },
    "med": {
        "line2": ((0, 0, 0), (2, 0, 0)),
        "line3": ((0, 0, 0), (2, 0, 0), (1, 0, 0)),
        "tri3": ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
        "tri6": ((0, 0, 0), (2, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
        "quad4": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
        "quad8": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0)),
        "quad9": ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0)),
        "tet4": ((0, 0, 0), (0, 2, 0), (2, 0, 0), (0, 0, 2)),
        "tet10": ((0, 0, 0), (0, 2, 0), (2, 0, 0), (0, 0, 2), (0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1)),
        "pyra5": ((0, 0, 0), (0, 2, 0), (2, 2, 0), (2, 0, 0), (1, 1, 2)),
        "penta6": ((0, 0, 0), (0, 2, 0), (2, 0, 0), (0, 0, 2), (0, 2, 2), (2, 0, 2)),
        "penta15": ((0, 0, 0), (0, 2, 0), (2, 0, 0), (0, 0, 2), (0, 2, 2), (2, 0, 2), (0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 1, 2), (1, 1, 2), (1, 0, 2), (0, 0, 1), (0, 2, 1), (2, 0, 1)),
        "hex8": ((0, 0, 0), (0, 2, 0), (2, 2, 0), (2, 0, 0), (0, 0, 2), (0, 2, 2), (2, 2, 2), (2, 0, 2)),
        "hex20": ((0, 0, 0), (0, 2, 0), (2, 2, 0), (2, 0, 0), (0, 0, 2), (0, 2, 2), (2, 2, 2), (2, 0, 2), (0, 1, 0), (1, 2, 0), (2, 1, 0), (1, 0, 0), (0, 1, 2), (1, 2, 2), (2, 1, 2), (1, 0, 2), (0, 0, 1), (0, 2, 1), (2, 2, 1), (2, 0, 1)),
        "hex27": ((0, 0, 0), (0, 2, 0), (2, 2, 0), (2, 0, 0), (0, 0, 2), (0, 2, 2), (2, 2, 2), (2, 0, 2), (0, 1, 0), (1, 2, 0), (2, 1, 0), (1, 0, 0), (0, 1, 2), (1, 2, 2), (2, 1, 2), (1, 0, 2), (0, 0, 1), (0, 2, 1), (2, 2, 1), (2, 0, 1), (1, 1, 0), (0, 1, 1), (1, 2, 1), (2, 1, 1), (1, 0, 1), (1, 1, 2), (1, 1, 1)),
    },
}
# fmt: on

FORMATS = tuple(_NODES)


@cache
def _permutation(name: str, source: str, target: str) -> tuple[int, ...]:
    src, dst = _NODES[source][name], _NODES[target][name]
    where = {p: i for i, p in enumerate(src)}
    return tuple(where[p] for p in dst)


def permutation(name: str, source: str, target: str = INTERNAL) -> NDArray[np.int64]:
    """Column order `perm` such that ``cells_in_target = cells_in_source[:, perm]``."""
    ct = cell_type(name)
    for fmt in (source, target):
        if fmt not in _NODES:
            raise ValueError(f"unknown node order {fmt!r}; known: {', '.join(FORMATS)}")
    if ct.nodes == 1:
        return np.zeros(1, dtype=np.int64)  # a vertex: nothing to permute
    for fmt in (source, target):
        if ct.name not in _NODES[fmt]:
            raise ValueError(f"no {fmt} node order for {ct.name}")
    return np.array(_permutation(ct.name, source, target), dtype=np.int64)


def reorder(cells: NDArray, name: str, source: str, target: str = INTERNAL) -> NDArray[np.int64]:
    """`cells` (n, nodes) from `source` node order to `target` order."""
    cells = np.asarray(cells, dtype=np.int64)
    perm = permutation(name, source, target)
    if np.array_equal(perm, np.arange(len(perm))):
        return cells
    return cells[:, perm]
