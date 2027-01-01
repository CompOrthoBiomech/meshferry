"""The in-memory mesh every reader returns and every writer takes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .cells import CellType, cell_type


def _out_of_range(indices: NDArray | list[int], n: int) -> bool:
    """True if any index is not in 0..n-1."""
    ids = np.asarray(indices)
    return bool(np.any((ids < 0) | (ids >= n)))


@dataclass(frozen=True)
class CellBlock:
    """Cells of one type.

    `cells` is (n, nodes per cell): 0-based point indices, in FEBio node order.
    `cell_data` arrays have one row per cell of this block.
    `label`: optional, the source format's own name for these cells where `type` alone is
    ambiguous (Abaqus ``C3D8R`` vs ``C3D8``, both hex8). Writers of that format use it when
    it is valid for `type`; others ignore it.
    """

    type: str
    cells: NDArray[np.int64]
    cell_data: Mapping[str, NDArray] = field(default_factory=dict)
    label: str | None = None

    def __post_init__(self) -> None:
        ct = cell_type(self.type)
        cells = np.asarray(self.cells)
        if cells.ndim != 2 or cells.shape[1] != ct.nodes:
            raise ValueError(f"{self.type} cells must be (n, {ct.nodes}), got shape {cells.shape}")
        if cells.size and not np.issubdtype(cells.dtype, np.integer):
            raise TypeError(f"{self.type} cells must be integer point indices, got {cells.dtype}")
        object.__setattr__(self, "cells", cells.astype(np.int64, copy=False))
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError(f"{self.type} label must be a string or None, got {type(self.label).__name__}")
        for name, values in self.cell_data.items():
            if len(values) != len(cells):
                raise ValueError(f"cell data {name!r}: {len(values)} rows for {len(cells)} {self.type} cells")

    @property
    def cell_type(self) -> CellType:
        return cell_type(self.type)

    @property
    def dimension(self) -> int:
        return self.cell_type.dimension

    def __len__(self) -> int:
        return len(self.cells)


@dataclass(frozen=True)
class Mesh:
    """Points, cell blocks (in file order) and named sets.

    - `point_sets`: name -> sorted point indices (Gmsh physical groups of points,
      Abaqus ``*NSET``, MED node groups).
    - `cell_sets`: name -> {block index: cell indices within that block} (Gmsh physical
      groups, Abaqus ``*ELSET``, MED cell groups). A set may span blocks of different types.
    """

    points: NDArray[np.float64]
    blocks: list[CellBlock] = field(default_factory=list)
    point_data: Mapping[str, NDArray] = field(default_factory=dict)
    point_sets: Mapping[str, NDArray[np.int64]] = field(default_factory=dict)
    cell_sets: Mapping[str, Mapping[int, NDArray[np.int64]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError(f"points must be (n, 2) or (n, 3), got shape {points.shape}")
        object.__setattr__(self, "points", points)
        n = len(points)
        for b in self.blocks:
            if _out_of_range(b.cells, n):
                raise ValueError(f"{b.type} cells refer to points outside 0..{n - 1}")
        for name, values in self.point_data.items():
            if len(values) != n:
                raise ValueError(f"point data {name!r}: {len(values)} rows for {n} points")
        for name, ids in self.point_sets.items():
            if _out_of_range(ids, n):
                raise ValueError(f"point set {name!r} refers to points outside 0..{n - 1}")
        for name, members in self.cell_sets.items():
            for b, ids in members.items():
                if not 0 <= b < len(self.blocks):
                    raise ValueError(f"cell set {name!r} refers to block {b}; the mesh has {len(self.blocks)}")
                if _out_of_range(ids, len(self.blocks[b])):
                    raise ValueError(f"cell set {name!r} refers to cells outside block {b} ({self.blocks[b].type})")

    def blocks_of_dimension(self, dimension: int) -> Iterator[tuple[int, CellBlock]]:
        """(block index, block) of every block of that topological dimension."""
        return ((i, b) for i, b in enumerate(self.blocks) if b.dimension == dimension)

    def cell_set(self, name: str) -> list[tuple[CellBlock, NDArray[np.int64]]]:
        """The cells of a named set, per block: [(block, connectivity of the member cells)]."""
        try:
            members = self.cell_sets[name]
        except KeyError:
            raise KeyError(f"no cell set {name!r}; sets: {', '.join(self.cell_sets) or 'none'}") from None
        return [(self.blocks[b], self.blocks[b].cells[np.asarray(ids, dtype=np.int64)]) for b, ids in members.items()]
