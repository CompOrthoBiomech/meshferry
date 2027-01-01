"""Abaqus .inp reader: the mesh part of an input file.

Read: ``*NODE``, ``*ELEMENT``, ``*NSET``, ``*ELSET`` (labels, set names, ``GENERATE``),
``*SURFACE`` (``TYPE=ELEMENT`` faces S1..S6 / SPOS / SNEG, ``TYPE=NODE``), ``*INCLUDE``,
and ``*PART`` / ``*ASSEMBLY`` / ``*INSTANCE`` (flattened: each instance's nodes placed by
its translation and rotation). Every other keyword (materials, steps, ...) is skipped.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..mesh import CellBlock, Mesh
from ..node_order import reorder
from ._elements import element_type, shell_sides, solid_faces


@dataclass
class _Keyword:
    name: str  # upper case, no '*'
    params: dict[str, str]  # upper-case keys; values as written ('' for flags)
    data: list[str]
    where: str  # file:line, for messages


def _params(text: str) -> dict[str, str]:
    out = {}
    for item in re.findall(r'(?:[^,"]|"[^"]*")+', text):
        key, _, value = item.partition("=")
        out[key.strip().upper()] = value.strip().strip('"')
    return out


def _keywords(path: Path, seen: tuple[Path, ...] = ()) -> list[_Keyword]:
    if path.resolve() in seen:
        raise ValueError(f"*INCLUDE loop: {path}")
    lines = path.read_text(errors="replace").splitlines()
    out: list[_Keyword] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line.startswith("*") or line.startswith("**"):
            if line and not line.startswith("**") and out:
                out[-1].data.append(line)
            continue
        where = f"{path.name}:{i}"
        head = line[1:]
        while head.rstrip().endswith(",") and i < len(lines) and not lines[i].lstrip().startswith("*"):
            head += lines[i].strip()
            i += 1
        name, _, rest = head.partition(",")
        kw = _Keyword(" ".join(name.upper().split()), _params(rest), [], where)
        if kw.name == "INCLUDE":
            target = kw.params.get("INPUT", "")
            out += _keywords((path.parent / target), (*seen, path.resolve()))
            continue
        out.append(kw)
    return out


def _numbers(lines: list[str], dtype) -> NDArray:
    text = ",".join(lines).replace(",", " ").split()
    try:
        return np.array(text, dtype=dtype)
    except ValueError:
        bad = next(t for t in text if not _is_number(t, dtype))
        raise ValueError(f"not a number: {bad!r}") from None


def _items(lines: list[str]) -> list[str]:
    """Comma-separated items of data lines (set names may be quoted)."""
    return [t.strip().strip('"') for t in ",".join(lines).split(",") if t.strip()]


def _is_number(token: str, dtype) -> bool:
    try:
        dtype(token)
    except ValueError:
        return False
    return True


@dataclass
class _Scope:
    """A part (or the file outside parts, or the assembly): its mesh and set definitions."""

    node_labels: list[NDArray[np.int64]] = field(default_factory=list)
    coords: list[NDArray[np.float64]] = field(default_factory=list)
    elements: list[tuple[str, NDArray[np.int64], NDArray[np.int64]]] = field(default_factory=list)
    nsets: list[_Keyword] = field(default_factory=list)
    elsets: list[_Keyword] = field(default_factory=list)
    surfaces: list[_Keyword] = field(default_factory=list)


@dataclass
class _Instance:
    name: str
    scope: _Scope
    prefix: str  # "<instance>." for set names, or ""
    node_labels: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    node_index: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    elem_labels: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    elem_block: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    elem_row: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    nsets: dict[str, tuple[str, NDArray[np.int64]]] = field(default_factory=dict)  # UPPER -> (name, points)
    elsets: dict[str, tuple[str, list[tuple[int, int]]]] = field(default_factory=dict)  # UPPER -> (name, cells)
    internal: set[str] = field(default_factory=set)  # UPPER names of INTERNAL sets: usable, not returned


def _rotation(axis_a: NDArray, axis_b: NDArray, degrees: float) -> NDArray:
    k = axis_b - axis_a
    k = k / np.linalg.norm(k)
    t = np.radians(degrees)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * kx + (1 - np.cos(t)) * kx @ kx


def _place(coords: NDArray, data: list[str], where: str) -> NDArray:
    """Instance placement: translation (line 1), then rotation about an axis (line 2)."""
    x = coords.copy()
    if data:
        t = _numbers(data[:1], float)
        x[:, : len(t)] += t[: x.shape[1]]
    if len(data) > 1:
        r = _numbers(data[1:2], float)
        if len(r) != 7:
            raise ValueError(f"{where}: *INSTANCE rotation needs 7 numbers, got {len(r)}")
        a, b = r[:3], r[3:6]
        x = a + (x - a) @ _rotation(a, b, r[6]).T
    return x


class _Model:
    def __init__(self, keywords: list[_Keyword]) -> None:
        self.parts: dict[str, _Scope] = {}
        self.root = _Scope()
        self.assembly = _Scope()
        self.placements: list[tuple[str, str, list[str], str]] = []  # instance, part, data, where
        scope = self.root
        in_assembly = False
        for kw in keywords:
            n = kw.name
            if n == "PART":
                scope = self.parts.setdefault(kw.params.get("NAME", "").upper(), _Scope())
            elif n in ("END PART", "END ASSEMBLY"):
                scope, in_assembly = self.root, False
            elif n == "ASSEMBLY":
                scope, in_assembly = self.assembly, True
            elif n == "INSTANCE":
                self.placements.append(
                    (kw.params.get("NAME", ""), kw.params.get("PART", "").upper(), kw.data, kw.where)
                )
            elif n == "END INSTANCE":
                scope = self.assembly if in_assembly else self.root
            elif n == "NODE":
                self._node(scope, kw)
            elif n == "ELEMENT":
                self._element(scope, kw)
            elif n == "NSET":
                scope.nsets.append(kw)
            elif n == "ELSET":
                scope.elsets.append(kw)
            elif n == "SURFACE":
                scope.surfaces.append(kw)

    @staticmethod
    def _node(scope: _Scope, kw: _Keyword) -> None:
        if kw.params.get("SYSTEM", "R").upper() != "R":
            raise ValueError(f"{kw.where}: *NODE, SYSTEM={kw.params['SYSTEM']} is not supported")
        if not kw.data:
            return
        widths = {line.rstrip(", ").count(",") for line in kw.data}
        if len(widths) == 1:
            rows = _numbers([line.rstrip(", ") for line in kw.data], float).reshape(len(kw.data), -1)
        else:  # lines with different numbers of coordinates
            w = max(widths) + 1
            rows = np.zeros((len(kw.data), w))
            for i, line in enumerate(kw.data):
                v = _numbers([line.rstrip(", ")], float)
                rows[i, : len(v)] = v
        labels = rows[:, 0].astype(np.int64)
        xyz = np.zeros((len(rows), 3))
        xyz[:, : min(3, rows.shape[1] - 1)] = rows[:, 1:4]
        scope.node_labels.append(labels)
        scope.coords.append(xyz)
        if "NSET" in kw.params:
            scope.nsets.append(_Keyword("NSET", {"NSET": kw.params["NSET"]}, [",".join(map(str, labels))], kw.where))

    @staticmethod
    def _element(scope: _Scope, kw: _Keyword) -> None:
        name = kw.params.get("TYPE", "")
        if not name:
            raise ValueError(f"{kw.where}: *ELEMENT without TYPE")
        ct = element_type(name)
        values = _numbers(kw.data, np.int64) if kw.data else np.empty(0, np.int64)
        if len(values) % (ct.nodes + 1):
            raise ValueError(f"{kw.where}: *ELEMENT, TYPE={name} needs {ct.nodes} nodes per element")
        rows = values.reshape(-1, ct.nodes + 1)
        if np.any(rows[:, 1:] <= 0):
            raise ValueError(f"{kw.where}: *ELEMENT, TYPE={name}: omitted nodes (0) are not supported")
        scope.elements.append((name.upper(), rows[:, 0].copy(), rows[:, 1:].copy()))
        if "ELSET" in kw.params:
            data = [",".join(map(str, rows[:, 0]))]
            scope.elsets.append(_Keyword("ELSET", {"ELSET": kw.params["ELSET"]}, data, kw.where))


class _Lookup:
    """Label -> index within one instance (labels sorted once)."""

    def __init__(self, labels: NDArray[np.int64], what: str) -> None:
        self.order = np.argsort(labels, kind="stable")
        self.sorted = labels[self.order]
        self.what = what

    def __call__(self, labels: NDArray[np.int64], where: str) -> NDArray[np.int64]:
        i = np.searchsorted(self.sorted, labels)
        i[i == len(self.sorted)] = 0
        bad = self.sorted[i] != labels if len(self.sorted) else np.ones(len(labels), bool)
        if np.any(bad):
            raise ValueError(f"{where}: {self.what} {int(labels[bad][0])} is not defined")
        return self.order[i]


def read(path: str | Path) -> Mesh:
    """Read the mesh of an Abaqus input file.

    - One cell block per Abaqus element type (C3D8 and C3D8R are separate hex8 blocks), in
      order of first appearance, with the type name (upper case) as the block's `label`;
      connectivity in FEBio node order. Node and element labels
      are ``point_data["id"]`` / ``cell_data["id"]``.
    - ``*NSET`` -> point sets, ``*ELSET`` -> cell sets, element-based ``*SURFACE`` -> a cell
      set of face cells (tri/quad blocks added after the element blocks, outward), node-based
      ``*SURFACE`` -> a point set.
    - Parts are flattened: each instance's nodes are placed; with more than one instance,
      part-level set names get the instance prefix ``<instance>.<set>``.
    """
    model = _Model(_keywords(Path(path)))
    instances: list[_Instance] = []
    if model.placements:
        prefix = len(model.placements) > 1
        for name, part, _, where in model.placements:
            if part not in model.parts:
                raise ValueError(f"{where}: *INSTANCE {name} refers to part {part!r}, which is not defined")
            instances.append(_Instance(name, model.parts[part], f"{name}." if prefix else ""))
    for scope, name in ((model.root, ""), (model.assembly, "")):
        if scope.node_labels or scope.elements or scope.nsets or scope.elsets or scope.surfaces:
            instances.append(_Instance(name, scope, ""))
    by_name = {inst.name.upper(): inst for inst in instances if inst.name}
    placement = {name.upper(): (data, where) for name, _, data, where in model.placements}

    # Points.
    points, labels = [], []
    start = 0
    for inst in instances:
        s = inst.scope
        inst.node_labels = np.concatenate(s.node_labels) if s.node_labels else np.empty(0, np.int64)
        xyz = np.concatenate(s.coords) if s.coords else np.empty((0, 3))
        if inst.name.upper() in placement:
            xyz = _place(xyz, *placement[inst.name.upper()])
        inst.node_index = np.arange(start, start + len(xyz))
        start += len(xyz)
        points.append(xyz)
        labels.append(inst.node_labels)
    node_lookups = [_Lookup(inst.node_labels, "node") for inst in instances]

    # Element blocks, one per Abaqus type.
    block_names: list[str] = []
    block_cells: list[list[NDArray[np.int64]]] = []
    block_ids: list[list[NDArray[np.int64]]] = []
    for inst, lookup in zip(instances, node_lookups, strict=True):
        eb, er, el = [], [], []
        for name, ids, conn in inst.scope.elements:
            if name not in block_names:
                block_names.append(name)
                block_cells.append([])
                block_ids.append([])
            b = block_names.index(name)
            ct = element_type(name)
            cells = inst.node_index[lookup(conn.ravel(), f"*ELEMENT {name}")].reshape(conn.shape)
            if ct.dimension > 0:
                cells = reorder(cells, ct.name, "abaqus")
            row0 = sum(len(c) for c in block_cells[b])
            block_cells[b].append(cells)
            block_ids[b].append(ids)
            eb.append(np.full(len(ids), b))
            er.append(np.arange(row0, row0 + len(ids)))
            el.append(ids)
        inst.elem_labels = np.concatenate(el) if el else np.empty(0, np.int64)
        inst.elem_block = np.concatenate(eb) if eb else np.empty(0, np.int64)
        inst.elem_row = np.concatenate(er) if er else np.empty(0, np.int64)
    blocks = [
        CellBlock(element_type(n).name, np.concatenate(c), {"id": np.concatenate(i)}, label=n)
        for n, c, i in zip(block_names, block_cells, block_ids, strict=True)
    ]
    elem_lookups = [_Lookup(inst.elem_labels, "element") for inst in instances]

    # Sets, in each instance's own numbering; assembly sets may name an instance.
    def target(inst: _Instance, kw: _Keyword) -> int:
        if "INSTANCE" in kw.params:
            name = kw.params["INSTANCE"].upper()
            if name not in by_name:
                raise ValueError(f"{kw.where}: instance {kw.params['INSTANCE']!r} is not defined")
            return instances.index(by_name[name])
        return instances.index(inst)

    def resolve(i: int, kw: _Keyword, key: str) -> tuple[int, NDArray[np.int64] | None, list[str]]:
        """(instance, labels, names of other sets) of a set definition."""
        tokens = _items(kw.data)
        if "GENERATE" in kw.params:
            v = _numbers(kw.data, np.int64).reshape(-1, 3) if len(tokens) % 3 == 0 else None
            if v is None:
                v = _numbers(kw.data, np.int64).reshape(-1, 2)
                v = np.column_stack([v, np.ones(len(v), np.int64)])
            return i, np.concatenate([np.arange(a, b + 1, c) for a, b, c in v.tolist()]), []
        numeric = [t for t in tokens if _is_number(t, int)]
        names = [t for t in tokens if not _is_number(t, int)]
        return i, np.array(numeric, np.int64), names

    for inst in instances:
        for kw in inst.scope.nsets:
            i, ids, names = resolve(target(inst, kw), kw, "NSET")
            owner = instances[i]
            pts = [owner.node_index[node_lookups[i](ids, kw.where)]] if ids is not None and len(ids) else []
            for ref in names:
                pts.append(_find(instances, owner, ref, "nsets", kw.where))
            _add(
                inst.nsets,
                inst.prefix,
                kw.params.get("NSET", ""),
                np.concatenate(pts) if pts else np.empty(0, np.int64),
            )
            if "INTERNAL" in kw.params:
                inst.internal.add("N:" + kw.params.get("NSET", "").upper())
        for kw in inst.scope.elsets:
            i, ids, names = resolve(target(inst, kw), kw, "ELSET")
            owner = instances[i]
            cells: list[tuple[int, int]] = []
            if ids is not None and len(ids):
                k = elem_lookups[i](ids, kw.where)
                cells += list(zip(owner.elem_block[k].tolist(), owner.elem_row[k].tolist(), strict=True))
            for ref in names:
                cells += _find(instances, owner, ref, "elsets", kw.where)
            _add(inst.elsets, inst.prefix, kw.params.get("ELSET", ""), cells)
            if "INTERNAL" in kw.params:
                inst.internal.add("E:" + kw.params.get("ELSET", "").upper())

    point_sets: dict[str, NDArray[np.int64]] = {}
    cell_members: dict[str, dict[int, set[int]]] = {}
    for inst in instances:
        for key, (name, pts) in inst.nsets.items():
            if "N:" + key not in inst.internal:
                point_sets[name] = np.unique(pts)
        for key, (name, cells) in inst.elsets.items():
            if "E:" + key in inst.internal:
                continue
            members = cell_members.setdefault(name, {})
            for b, r in cells:
                members.setdefault(b, set()).add(r)

    # Surfaces: face cells in new blocks.
    face_blocks: dict[str, dict[tuple[int, ...], int]] = {}
    for inst in instances:
        for kw in inst.scope.surfaces:
            name = inst.prefix + kw.params.get("NAME", "")
            kind = kw.params.get("TYPE", "ELEMENT").upper()
            if kind == "NODE":
                pts = []
                for line in kw.data:
                    ref = line.split(",")[0].strip().strip('"')
                    if _is_number(ref, int):
                        pts.append(inst.node_index[node_lookups[instances.index(inst)](np.array([int(ref)]), kw.where)])
                    else:
                        pts.append(_find(instances, inst, ref, "nsets", kw.where))
                point_sets[name] = np.unique(np.concatenate(pts)) if pts else np.empty(0, np.int64)
                continue
            if kind != "ELEMENT":
                warnings.warn(f"{kw.where}: *SURFACE, TYPE={kind} skipped (not a mesh surface)", stacklevel=2)
                continue
            for line in kw.data:
                parts = [p.strip().strip('"') for p in line.split(",")]
                if len(parts) < 2 or not parts[1]:
                    raise ValueError(f"{kw.where}: surface {name}: a face (S1, SPOS, ...) is needed per line")
                ref, face = parts[0], parts[1].upper()
                if _is_number(ref, int):
                    k = elem_lookups[instances.index(inst)](np.array([int(ref)]), kw.where)
                    cells = list(zip(inst.elem_block[k].tolist(), inst.elem_row[k].tolist(), strict=True))
                else:
                    cells = _find(instances, inst, ref, "elsets", kw.where)
                for b, r in cells:
                    face_type, nodes = _face(blocks[b].type, face, kw.where)
                    rows = face_blocks.setdefault(face_type, {})
                    conn = tuple(blocks[b].cells[r][list(nodes)].tolist())
                    row = rows.setdefault(conn, len(rows))  # a face in several surfaces is one cell
                    index = len(blocks) + list(face_blocks).index(face_type)
                    cell_members.setdefault(name, {}).setdefault(index, set()).add(row)
    for face_type, rows in face_blocks.items():
        blocks.append(CellBlock(face_type, np.array(list(rows), np.int64)))

    return Mesh(
        points=np.concatenate(points) if points else np.empty((0, 3)),
        blocks=blocks,
        point_data={"id": np.concatenate(labels)} if labels else {},
        point_sets=point_sets,
        cell_sets={
            name: {b: np.array(sorted(rows), np.int64) for b, rows in sorted(members.items())}
            for name, members in cell_members.items()
            if members
        },
    )


def _face(cell: str, face: str, where: str) -> tuple[str, tuple[int, ...]]:
    if face in ("SPOS", "SNEG"):
        if cell not in ("tri3", "tri6", "quad4", "quad8", "quad9"):
            raise ValueError(f"{where}: {face} needs a shell or membrane element, not {cell}")
        return shell_sides(cell)[face == "SNEG"]
    m = re.fullmatch(r"S(\d)", face)
    if not m:
        raise ValueError(f"{where}: face {face} is not supported (S1..S6, SPOS, SNEG are)")
    faces = solid_faces(cell)
    k = int(m.group(1))
    if not 1 <= k <= len(faces):
        raise ValueError(f"{where}: {cell} has faces S1..S{len(faces)}, not {face}")
    return faces[k - 1]


def _add(store: dict, prefix: str, name: str, value) -> None:
    key = name.upper()
    if key in store:  # a set defined again adds to it
        old = store[key][1]
        value = np.concatenate([old, value]) if isinstance(old, np.ndarray) else old + value
        store[key] = (store[key][0], value)
    else:
        store[key] = (prefix + name, value)


def _find(instances: list[_Instance], owner: _Instance, ref: str, kind: str, where: str):
    """A set by name: in `owner`, or ``<instance>.<set>``."""
    inst, name = owner, ref
    if "." in ref:
        head, _, tail = ref.partition(".")
        match = [i for i in instances if i.name.upper() == head.upper()]
        if match:
            inst, name = match[0], tail
    store = getattr(inst, kind)
    if name.upper() not in store:
        raise ValueError(f"{where}: {kind[:-1]} {ref!r} is not defined (define sets before using them)")
    return store[name.upper()][1]
