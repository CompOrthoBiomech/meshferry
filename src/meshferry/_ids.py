"""Node and element numbers for writers (design decision 3).

Writers keep ``point_data["id"]`` and ``cell_data["id"]`` when asked to and they are usable:
cells without an id (no ``id`` array, or an id <= 0) get new numbers after the largest id;
ids that repeat cannot be kept, so everything is numbered from 1, with a warning.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh


def _integer(values: object) -> NDArray[np.int64] | None:
    a = np.asarray(values)
    if a.ndim != 1 or (a.size and not np.issubdtype(a.dtype, np.integer)):
        return None
    return a.astype(np.int64)


def point_ids(mesh: Mesh, keep: bool) -> NDArray[np.int64]:
    """Numbers for the points: their ids, else 1..n."""
    n = len(mesh.points)
    given = _integer(mesh.point_data["id"]) if keep and "id" in mesh.point_data else None
    if given is None:
        return np.arange(1, n + 1, dtype=np.int64)
    missing = given <= 0
    kept = given[~missing]
    if len(np.unique(kept)) != len(kept):
        warnings.warn("point data 'id' repeats; numbering points from 1", stacklevel=3)
        return np.arange(1, n + 1, dtype=np.int64)
    out = given.copy()
    start = int(np.sort(kept)[-1]) + 1 if len(kept) else 1
    out[missing] = np.arange(start, start + int(missing.sum()), dtype=np.int64)
    return out


def cell_ids(mesh: Mesh, keep: bool, extra: int = 0) -> tuple[list[NDArray[np.int64]], NDArray[np.int64]]:
    """Numbers for each block's cells, and `extra` more after them."""
    given = [_integer(b.cell_data["id"]) if keep and "id" in b.cell_data else None for b in mesh.blocks]
    kept = np.concatenate([g[g > 0] for g in given if g is not None] or [np.empty(0, np.int64)])
    if len(np.unique(kept)) != len(kept):
        warnings.warn("cell data 'id' repeats; numbering cells from 1", stacklevel=3)
        given, kept = [None] * len(mesh.blocks), np.empty(0, np.int64)
    next_id = int(np.sort(kept)[-1]) + 1 if len(kept) else 1
    out = []
    for b, g in zip(mesh.blocks, given, strict=True):
        ids = np.zeros(len(b), np.int64) if g is None else g.copy()
        missing = ids <= 0
        ids[missing] = np.arange(next_id, next_id + int(missing.sum()), dtype=np.int64)
        next_id += int(missing.sum())
        out.append(ids)
    return out, np.arange(next_id, next_id + extra, dtype=np.int64)
