"""Gmsh MSH files. Reads MSH 4.1 (ASCII and binary); writing comes next."""

from ._msh41 import read

__all__ = ["read"]
