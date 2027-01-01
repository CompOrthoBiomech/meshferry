"""meshferry: slim, typed mesh file translation for finite element work.

Formats: Gmsh MSH 4.1 (`meshferry.gmsh`), VTU (`meshferry.vtu`), Abaqus .inp
(`meshferry.abaqus`), MED (`meshferry.med`); surfaces: VTP (`meshferry.vtp`), STL
(`meshferry.stl`), PLY (`meshferry.ply`), OBJ (`meshferry.obj`). Planned (docs/design.md):
legacy VTK.
"""

from importlib.metadata import version

from .cells import CELL_TYPES, CellType, cell_type
from .mesh import CellBlock, Mesh

__all__ = ["CELL_TYPES", "CellBlock", "CellType", "Mesh", "cell_type"]
__version__ = version("meshferry")
