"""VTP (VTK XML PolyData) files: read and write surface, line and vertex meshes."""

from ._read import read
from ._write import write

__all__ = ["read", "write"]
