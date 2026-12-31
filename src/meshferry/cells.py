"""Cell types: meshferry's names and their ids in each file format.

Names follow FEBio (``tet4``, ``hex20``, ``tri3``, ...). Connectivity inside meshferry
is 0-based and in VTK node order; each reader permutes its format's order into it,
and each writer permutes back. Those permutations live with the readers, next to the
format documentation they come from.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CellType:
    name: str
    dimension: int  # topological: 0 vertex, 1 line, 2 face, 3 solid
    nodes: int
    vtk: int  # VTK cell type id
    gmsh: int  # Gmsh element type number (MSH 2.2 and 4.1)


#: Every cell type meshferry knows, by name.
CELL_TYPES: dict[str, CellType] = {
    c.name: c
    for c in (
        CellType("vertex", 0, 1, vtk=1, gmsh=15),
        CellType("line2", 1, 2, vtk=3, gmsh=1),
        CellType("line3", 1, 3, vtk=21, gmsh=8),
        CellType("tri3", 2, 3, vtk=5, gmsh=2),
        CellType("tri6", 2, 6, vtk=22, gmsh=9),
        CellType("quad4", 2, 4, vtk=9, gmsh=3),
        CellType("quad8", 2, 8, vtk=23, gmsh=16),
        CellType("quad9", 2, 9, vtk=28, gmsh=10),
        CellType("tet4", 3, 4, vtk=10, gmsh=4),
        CellType("tet10", 3, 10, vtk=24, gmsh=11),
        CellType("pyra5", 3, 5, vtk=14, gmsh=7),
        CellType("penta6", 3, 6, vtk=13, gmsh=6),
        CellType("penta15", 3, 15, vtk=26, gmsh=18),
        CellType("hex8", 3, 8, vtk=12, gmsh=5),
        CellType("hex20", 3, 20, vtk=25, gmsh=17),
        CellType("hex27", 3, 27, vtk=29, gmsh=12),
    )
}

BY_VTK: dict[int, CellType] = {c.vtk: c for c in CELL_TYPES.values()}
BY_GMSH: dict[int, CellType] = {c.gmsh: c for c in CELL_TYPES.values()}


def cell_type(name: str) -> CellType:
    """The CellType called `name`; a ValueError naming the known types otherwise."""
    try:
        return CELL_TYPES[name]
    except KeyError:
        raise ValueError(f"unknown cell type {name!r}; known: {', '.join(CELL_TYPES)}") from None
