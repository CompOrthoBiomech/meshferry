"""Abaqus .inp files (the mesh: nodes, elements, sets, surfaces): read and write."""

from ._elements import DEFAULT_NAMES, element_type
from ._read import read
from ._write import write

__all__ = ["DEFAULT_NAMES", "element_type", "read", "write"]
