"""Gmsh MSH 4.1 writer (ASCII and binary).

Gmsh attaches physical groups to entities, not to elements, so the writer makes the
entities: within each dimension, elements with the same original entity
(``cell_data["gmsh:entity"]``, if present) and the same cell sets share an entity. Points
are written in their order and elements in block order, as runs of node and element
blocks (gmsh accepts several blocks for one entity), so reading the file back gives the
same point and cell order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..cells import CellType, cell_type
from ..mesh import Mesh
from ..node_order import reorder

_UNNAMED = re.compile(r"physical_(\d+)_(\d+)")
_LE_INT, _LE_SIZE, _LE_DOUBLE = np.dtype("<i4"), np.dtype("<u8"), np.dtype("<f8")


@dataclass
class _Entity:
    dim: int
    original: int  # entity tag from cell_data["gmsh:entity"], or -1
    sets: tuple[str, ...]
    tag: int = 0
    physical: list[int] = field(default_factory=list)
    nodes: list[NDArray[np.int64]] = field(default_factory=list)  # point indices it uses


@dataclass
class _Run:
    entity: _Entity
    gmsh_type: int
    tags: NDArray[np.int64]
    nodes: NDArray[np.int64]  # (n, k) point indices, Gmsh order


class _Out:
    """Section writer: ASCII lines or little-endian binary records."""

    def __init__(self, binary: bool) -> None:
        self.binary = binary
        self.chunks: list[bytes] = []

    def text(self, s: str) -> None:
        self.chunks.append(s.encode())

    def record(self, *items: tuple[str, object]) -> None:
        """One line (ASCII) or the items' bytes (binary); kinds: i int, s size_t, d double."""
        if not self.binary:
            values = [v for _, arr in items for v in np.atleast_1d(arr).tolist()]
            self.text(" ".join(map(repr, values)) + "\n")
            return
        dtypes = {"i": _LE_INT, "s": _LE_SIZE, "d": _LE_DOUBLE}
        for kind, arr in items:
            self.chunks.append(np.asarray(arr, dtype=dtypes[kind]).tobytes())

    def rows(self, kind: str, table: NDArray) -> None:
        """A 2D table, one row per line in ASCII."""
        if self.binary:
            self.chunks.append(np.ascontiguousarray(table, dtype={"s": _LE_SIZE, "d": _LE_DOUBLE}[kind]).tobytes())
        elif len(table):
            self.text("\n".join(" ".join(map(repr, row)) for row in table.tolist()) + "\n")

    def end(self, name: str) -> None:
        self.text(f"\n$End{name}\n" if self.binary else f"$End{name}\n")


def _tags(values: NDArray | None, n: int, what: str) -> NDArray[np.int64] | None:
    """`values` as Gmsh tags (unique positive integers), or None if there are none."""
    if values is None:
        return None
    tags = np.asarray(values)
    if tags.ndim != 1 or (tags.size and not np.issubdtype(tags.dtype, np.integer)):
        raise ValueError(f"{what} must be a 1D integer array to use as Gmsh tags")
    tags = tags.astype(np.int64)
    if np.any(tags <= 0) or len(np.unique(tags)) != n:
        raise ValueError(f"{what} must be unique positive integers to keep as Gmsh tags; pass keep_ids=False")
    return tags


def _element_tags(mesh: Mesh, keep_ids: bool, extra: int) -> tuple[list[NDArray[np.int64]], NDArray[np.int64]]:
    """Element tags per block, and `extra` more for point-set vertices."""
    given = [b.cell_data.get("id") if keep_ids else None for b in mesh.blocks]
    known = [np.asarray(g, dtype=np.int64) for g in given if g is not None]
    if known:
        _tags(np.concatenate(known), sum(map(len, known)), "cell data 'id'")
    next_tag = _span(np.concatenate(known))[1] + 1 if known else 1
    out = []
    for b, g in zip(mesh.blocks, given, strict=True):
        if g is not None:
            out.append(np.asarray(g, dtype=np.int64))
        else:
            out.append(np.arange(next_tag, next_tag + len(b), dtype=np.int64))
            next_tag += len(b)
    return out, np.arange(next_tag, next_tag + extra, dtype=np.int64)


def _span(tags: NDArray[np.int64]) -> tuple[int, int]:
    """(smallest, largest) tag, (0, 0) if none."""
    if not len(tags):
        return 0, 0
    ordered = np.sort(tags)
    return int(ordered[0]), int(ordered[-1])


def _check_name(name: str) -> None:
    if '"' in name or "\n" in name or "\r" in name:
        raise ValueError(f"set name {name!r}: Gmsh physical names cannot contain quotes or line breaks")


def write(path: str | Path, mesh: Mesh, *, binary: bool = False, keep_ids: bool = True) -> None:
    """Write `mesh` as a Gmsh MSH 4.1 file.

    - Node tags are ``point_data["id"]`` and element tags ``cell_data["id"]`` when
      `keep_ids` and present (they must be unique positive integers); otherwise from 1.
    - Each cell set becomes one physical group per dimension it has cells in. Sets named
      ``physical_<dim>_<tag>`` (how the reader names unnamed groups) are written unnamed
      with that tag.
    - A point set is a physical group of points: its points not already vertex cells of the
      cell set with the same name get a vertex element each (as Gmsh stores node groups),
      so reading the file back also gives them as vertex cells.
    - Other point and cell data are not written.
    """
    points = mesh.points
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    n_points = len(points)
    node_tags = _tags(mesh.point_data.get("id") if keep_ids else None, n_points, "point data 'id'")
    if node_tags is None:
        node_tags = np.arange(1, n_points + 1, dtype=np.int64)
    for name in [*mesh.cell_sets, *mesh.point_sets]:
        _check_name(name)

    # Point-set points that need a vertex element of their own.
    extra_sets: dict[int, list[str]] = {}
    for name, ids in mesh.point_sets.items():
        members = mesh.cell_sets.get(name, {})
        have = [mesh.blocks[b].cells[idx].ravel() for b, idx in members.items() if mesh.blocks[b].dimension == 0]
        covered = np.concatenate(have) if have else np.empty(0, np.int64)
        for p in np.setdiff1d(np.asarray(ids, dtype=np.int64), covered).tolist():
            extra_sets.setdefault(p, []).append(name)
    extra_points = np.array(sorted(extra_sets), dtype=np.int64)
    block_tags, extra_tags = _element_tags(mesh, keep_ids, len(extra_points))

    # Elements grouped into entities by (dimension, original entity, sets, [point]).
    entities: dict[tuple, _Entity] = {}
    runs: list[_Run] = []
    # Each source: cell type, cells, original entities, tags, {set name: member cell indices}.
    sources: list[tuple[CellType, NDArray[np.int64], NDArray | None, NDArray[np.int64], Mapping]] = [
        (
            b.cell_type,
            b.cells,
            b.cell_data.get("gmsh:entity"),
            tags,
            {name: members[i] for name, members in mesh.cell_sets.items() if i in members},
        )
        for i, (b, tags) in enumerate(zip(mesh.blocks, block_tags, strict=True))
    ]
    if len(extra_points):
        in_set: dict[str, list[int]] = {}
        for i, p in enumerate(extra_points.tolist()):
            for name in extra_sets[p]:
                in_set.setdefault(name, []).append(i)
        sources.append((cell_type("vertex"), extra_points[:, None], None, extra_tags, in_set))
    for ct, cells, original, tags, set_members in sources:
        if not len(cells):
            continue
        names = list(set_members)
        key_cols = [np.full(len(cells), -1, np.int64) if original is None else np.asarray(original, np.int64)]
        for name in names:
            member = np.zeros(len(cells), np.int64)
            member[np.asarray(set_members[name], dtype=np.int64)] = 1
            key_cols.append(member)
        if ct.dimension == 0:
            key_cols.append(cells[:, 0])
        keys, inverse = np.unique(np.column_stack(key_cols), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        gmsh_nodes = reorder(cells, ct.name, "febio", "gmsh") if ct.dimension > 0 else cells
        block_entities = []
        for row in keys.tolist():
            key = (ct.dimension, row[0], tuple(n for n, m in zip(names, row[1 : 1 + len(names)], strict=True) if m))
            if ct.dimension == 0:
                key += (row[-1],)
            if key not in entities:
                entities[key] = _Entity(ct.dimension, row[0], key[2])
            block_entities.append(entities[key])
        starts = np.flatnonzero(np.diff(inverse, prepend=-1))
        for start, stop in zip(starts.tolist(), [*starts[1:].tolist(), len(inverse)], strict=True):
            entity = block_entities[inverse[start]]
            runs.append(_Run(entity, ct.gmsh, tags[start:stop], gmsh_nodes[start:stop]))
            entity.nodes.append(gmsh_nodes[start:stop].ravel())

    # Entity tags: the original where it is still one entity, else the next free tag.
    max_dim = max((e.dim for e in entities.values()), default=3)
    orphan_dim = max(max_dim, 1)
    used: dict[int, set[int]] = {d: {e.original for e in entities.values() if e.dim == d} for d in range(4)}
    taken: dict[int, set[int]] = {d: set() for d in range(4)}

    def next_tag(dim: int) -> int:
        t = 1
        while t in used[dim] or t in taken[dim]:
            t += 1
        taken[dim].add(t)
        return t

    for e in entities.values():
        if e.original > 0 and e.original not in taken[e.dim]:
            e.tag = e.original
            taken[e.dim].add(e.tag)
    for e in entities.values():
        if not e.tag:
            e.tag = next_tag(e.dim)

    # Physical groups: (dim, name) -> tag; named ones go in $PhysicalNames.
    groups: dict[tuple[int, str], int] = {}
    named: list[tuple[int, int, str]] = []
    for e in entities.values():
        for name in e.sets:
            groups.setdefault((e.dim, name), 0)
    for dim, name in groups:
        m = _UNNAMED.fullmatch(name)
        if m and int(m.group(1)) == dim:
            groups[(dim, name)] = int(m.group(2))
    for (dim, name), tag in groups.items():
        if not tag:
            t = 1
            while t in {v for (d, _), v in groups.items() if d == dim}:
                t += 1
            groups[(dim, name)] = t
            named.append((dim, t, name))
    for e in entities.values():
        e.physical = [groups[(e.dim, name)] for name in e.sets]

    # Nodes: each on the lowest-dimension entity using it; unused ones on an extra entity.
    node_entity: list[_Entity | None] = [None] * n_points
    owner = np.full(n_points, -1, np.int64)
    ordered = sorted(entities.values(), key=lambda e: e.dim)
    for i, e in enumerate(ordered):
        nodes = np.unique(np.concatenate(e.nodes))
        nodes = nodes[owner[nodes] == -1]
        owner[nodes] = i
    if np.any(owner == -1):
        orphan = _Entity(orphan_dim, -1, ())
        orphan.tag = next_tag(orphan_dim)
        orphan.nodes.append(np.flatnonzero(owner == -1))
        ordered.append(orphan)
        owner[owner == -1] = len(ordered) - 1
    for i in range(n_points):
        node_entity[i] = ordered[owner[i]]

    out = _Out(binary)
    out.text(f"$MeshFormat\n4.1 {int(binary)} 8\n")
    if binary:
        out.record(("i", 1))
        out.text("\n")
    out.end("MeshFormat")
    if named:
        out.text(f"$PhysicalNames\n{len(named)}\n")
        out.text("".join(f'{d} {t} "{name}"\n' for d, t, name in sorted(named)))
        out.text("$EndPhysicalNames\n")  # text in binary files too

    out.text("$Entities\n")
    by_dim = [[e for e in ordered if e.dim == d] for d in range(4)]
    out.record(("s", [len(es) for es in by_dim]))
    for d, es in enumerate(by_dim):
        for e in sorted(es, key=lambda e: e.tag):
            xyz = points[np.concatenate(e.nodes)]
            box = xyz[0] if d == 0 else np.concatenate([xyz.min(axis=0), xyz.max(axis=0)])
            items = [("i", e.tag), ("d", box), ("s", len(e.physical)), ("i", e.physical)]
            out.record(*(items if d == 0 else [*items, ("s", 0)]))
    out.end("Entities")

    out.text("$Nodes\n")
    starts = np.flatnonzero(np.diff(owner, prepend=-1)) if n_points else np.empty(0, np.int64)
    bounds = list(zip(starts.tolist(), [*starts[1:].tolist(), n_points], strict=True))
    out.record(("s", [len(bounds), n_points, *_span(node_tags)]))
    for start, stop in bounds:
        e = node_entity[start]
        assert e is not None
        out.record(("i", [e.dim, e.tag, 0]), ("s", stop - start))
        out.rows("s", node_tags[start:stop, None])
        out.rows("d", points[start:stop])
    out.end("Nodes")

    out.text("$Elements\n")
    all_tags = np.concatenate([r.tags for r in runs]) if runs else np.empty(0, np.int64)
    out.record(("s", [len(runs), len(all_tags), *_span(all_tags)]))
    for r in runs:
        out.record(("i", [r.entity.dim, r.entity.tag, r.gmsh_type]), ("s", len(r.tags)))
        out.rows("s", np.column_stack([r.tags, node_tags[r.nodes]]))
    out.end("Elements")
    Path(path).write_bytes(b"".join(out.chunks))
