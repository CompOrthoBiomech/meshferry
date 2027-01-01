"""MED files (Salome, Code_Aster, gmsh): read and write, with node and cell groups."""

from ._read import read
from ._write import write

__all__ = ["read", "write"]
