"""Abaqus .inp writer: nodes, elements, node and element sets, element-based surfaces."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .._ids import cell_ids, point_ids
from ..mesh import Mesh
from ..node_order import reorder
from ._elements import DEFAULT_NAMES, element_type, shell_sides, solid_faces

_PLAIN = re.compile(r"[A-Za-z_][\w.\-]*")


def _name(name: str) -> str:
    if '"' in name or "\n" in name or "\r" in name:
        raise ValueError(f"set name {name!r}: Abaqus names cannot contain quotes or line breaks")
    return name if _PLAIN.fullmatch(name) else f'"{name}"'


def _rows(values: NDArray[np.int64], per_line: int = 16) -> str:
    """Integers, `per_line` to a line, comma separated."""
    flat = values.ravel().tolist()
    lines = [", ".join(map(str, flat[i : i + per_line])) for i in range(0, len(flat), per_line)]
    return ",\n".join(lines) + "\n" if lines else ""


def _label(label: str | None, cell: str) -> str | None:
    """`label` if it is an Abaqus element name for `cell` cells, else None."""
    if not label:
        return None
    try:
        return label.upper() if element_type(label).name == cell else None
    except ValueError:
        return None


def _cyclic_equal(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    if len(a) != len(b) or set(a) != set(b):
        return False
    k = b.index(a[0])
    return a == b[k:] + b[:k]


def _surfaces(mesh: Mesh) -> tuple[dict[str, list[tuple[int, int, str]]], set[tuple[int, int]]]:
    """Decision 1: cells of cell sets that are faces of elements. Returns
    {set: [(element block, row, face label)]} and the (block, row) of the face cells used."""
    corners = {"tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4, "quad9": 4}
    wanted: set[tuple[int, ...]] = set()
    for members in mesh.cell_sets.values():
        for b, rows in members.items():
            n = corners.get(mesh.blocks[b].type)
            if n:
                wanted |= {tuple(sorted(r)) for r in mesh.blocks[b].cells[np.asarray(rows, np.int64), :n].tolist()}
    if not wanted:
        return {}, set()

    # Faces of solids, and both sides of shells, whose corners are wanted.
    found: dict[tuple[int, ...], list[tuple[int, int, str, tuple[int, ...]]]] = {}
    for b, block in enumerate(mesh.blocks):
        if block.dimension == 3:
            try:
                faces = solid_faces(block.type)
            except ValueError:
                continue
            sides = [(f"S{k + 1}", nodes[: corners[ft]]) for k, (ft, nodes) in enumerate(faces)]
        elif block.type in corners:
            sides = [
                (label, nodes[: corners[ft]])
                for label, (ft, nodes) in zip(("SPOS", "SNEG"), shell_sides(block.type), strict=True)
            ]
        else:
            continue
        for label, local in sides:
            rows = block.cells[:, list(local)]
            keys = np.sort(rows, axis=1).tolist()
            for r, (key, ring) in enumerate(zip(keys, rows.tolist(), strict=True)):
                key = tuple(key)
                if key in wanted:
                    found.setdefault(key, []).append((b, r, label, tuple(ring)))

    out: dict[str, list[tuple[int, int, str]]] = {}
    used: set[tuple[int, int]] = set()
    for name, members in mesh.cell_sets.items():
        for b, rows in members.items():
            n = corners.get(mesh.blocks[b].type)
            if not n:
                continue
            for r in np.asarray(rows, np.int64).tolist():
                ring = tuple(mesh.blocks[b].cells[r, :n].tolist())
                candidates = [c for c in found.get(tuple(sorted(ring)), []) if c[0] != b]
                if not candidates:
                    continue
                outward = [c for c in candidates if _cyclic_equal(ring, c[3])]
                eb, er, label, _ = (outward or candidates)[0]
                out.setdefault(name, []).append((eb, er, label))
                used.add((b, r))
    return out, used


def write(
    path: str | Path,
    mesh: Mesh,
    *,
    element_types: Mapping[str, str] | None = None,
    keep_ids: bool = True,
    surfaces: bool = True,
) -> None:
    """Write the mesh as an Abaqus input file (no parts: one flat model).

    - Element type names: `element_types` (meshferry type -> Abaqus name, e.g.
      ``{"tri3": "CPS3", "hex8": "C3D8R"}``) first; else the block's `label` if it is an
      Abaqus name for that cell type (the reader sets it, so C3D8R stays C3D8R); else
      ``abaqus.DEFAULT_NAMES`` (C3D4, C3D10, C3D8, S3, S4, T3D2, ...).
    - Node and element labels from ``id`` data when `keep_ids` (see meshferry._ids).
    - Point sets -> ``*NSET``; cell sets -> ``*ELSET``. With `surfaces`, cells of a cell set
      that are faces of solid elements (or sides of shells) become an element-based
      ``*SURFACE`` of the same name instead of elements (design decision 1). Face cells in
      no set are written as elements. Vertex cells become part of the ``*NSET`` of their
      set; vertex cells in no set cannot be written (Abaqus has no point element).
    """
    chosen = dict(element_types or {})
    for t, n in chosen.items():
        if element_type(n).name != t:
            raise ValueError(f"Abaqus element {n} is a {element_type(n).name}, not {t}")
    nodes = point_ids(mesh, keep_ids)
    labels, _ = cell_ids(mesh, keep_ids)
    faces, used = _surfaces(mesh) if surfaces else ({}, set())

    in_sets: set[tuple[int, int]] = set()
    for members in mesh.cell_sets.values():
        for b, rows in members.items():
            if mesh.blocks[b].dimension == 0:
                in_sets |= {(b, int(r)) for r in rows}

    out = ["*Heading\n** written by meshferry\n*Node\n"]
    points = mesh.points
    for label, p in zip(nodes.tolist(), points.tolist(), strict=True):
        out.append(f"{label}, " + ", ".join(map(repr, p)) + "\n")

    for b, block in enumerate(mesh.blocks):
        if block.dimension == 0:
            missing = len(block) - sum(1 for r in range(len(block)) if (b, r) in in_sets)
            if missing:
                raise ValueError(
                    f"{missing} vertex cells are in no set, and Abaqus has no point elements; put them in a "
                    "set (written as *NSET) or leave that block out"
                )
            continue
        name = chosen.get(block.type) or _label(block.label, block.type) or DEFAULT_NAMES.get(block.type)
        if name is None:
            raise ValueError(f"{block.type} cells cannot be written to Abaqus .inp (no Abaqus node order)")
        keep = np.array([(b, r) not in used for r in range(len(block))], bool)
        if not keep.any():
            continue
        cells = reorder(block.cells[keep], block.type, "febio", "abaqus")
        table = np.column_stack([labels[b][keep], nodes[cells]])
        out.append(f"*Element, type={name}\n")
        out += [_rows(row) for row in table]

    nsets: dict[str, list[NDArray[np.int64]]] = {}
    for name, ids in mesh.point_sets.items():
        nsets.setdefault(name, []).append(np.asarray(ids, np.int64))
    for name, members in mesh.cell_sets.items():
        for b, rows in members.items():
            if mesh.blocks[b].dimension == 0:
                nsets.setdefault(name, []).append(mesh.blocks[b].cells[np.asarray(rows, np.int64)].ravel())
    for name, parts in nsets.items():
        out.append(f"*Nset, nset={_name(name)}\n")
        out.append(_rows(nodes[np.unique(np.concatenate(parts))]))

    for name, members in mesh.cell_sets.items():
        ids = [
            labels[b][[r for r in np.asarray(rows, np.int64).tolist() if (b, r) not in used]]
            for b, rows in members.items()
            if mesh.blocks[b].dimension > 0
        ]
        ids = [i for i in ids if len(i)]
        if ids:
            out.append(f"*Elset, elset={_name(name)}\n")
            out.append(_rows(np.concatenate(ids)))
        if name in faces:
            by_face: dict[str, list[int]] = {}
            for eb, er, label in faces[name]:
                by_face.setdefault(label, []).append(int(labels[eb][er]))
            lines = []
            for label, elems in sorted(by_face.items()):
                internal = _name(f"_{name}_{label}")
                out.append(f"*Elset, elset={internal}, internal\n")
                out.append(_rows(np.unique(elems)))
                lines.append(f"{internal}, {label}\n")
            out.append(f"*Surface, type=ELEMENT, name={_name(name)}\n")
            out += lines
    Path(path).write_text("".join(out))
