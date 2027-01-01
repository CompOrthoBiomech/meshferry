"""Gmsh MSH files: read and write MSH 4.1 (ASCII and binary)."""

from ._msh41 import read
from ._write41 import write

__all__ = ["read", "write"]
