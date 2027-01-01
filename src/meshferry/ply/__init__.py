"""PLY (Stanford polygon) files, ASCII and binary: read and write triangle/quad surfaces.

- `vertex` element: x, y, z -> points; every other scalar property -> point data.
- `face` element: the list property ``vertex_indices`` (or ``vertex_index``) -> tri3 and
  quad4 cells (other polygons are refused); other scalar properties -> cell data.
- Other elements (edges, materials, ...) and other list properties are skipped with a
  warning. PLY has no sets: the writer warns and leaves them out.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..mesh import CellBlock, Mesh

__all__ = ["read", "write"]

_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}
_NAMES = {
    "i1": "char",
    "u1": "uchar",
    "i2": "short",
    "u2": "ushort",
    "i4": "int",
    "u4": "uint",
    "f4": "float",
    "f8": "double",
}
_INDEX_NAMES = ("vertex_indices", "vertex_index")
_COMPONENT = re.compile(r"^(.*)_(\d+)$")


@dataclass
class _Property:
    name: str
    dtype: str  # numpy code without byte order
    count_dtype: str | None = None  # set for list properties


@dataclass
class _Element:
    name: str
    count: int
    properties: list[_Property] = field(default_factory=list)


def _header(data: bytes) -> tuple[str, list[_Element], int]:
    """(format, elements, offset of the body)."""
    if not data.startswith(b"ply"):
        raise ValueError("not a PLY file (does not start with 'ply')")
    end = re.search(rb"end_header[ \t]*\r?\n", data)
    if end is None:
        raise ValueError("PLY header has no end_header")
    fmt = None
    elements: list[_Element] = []
    for raw in data[: end.start()].decode("latin-1").splitlines()[1:]:
        words = raw.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            elements.append(_Element(words[1], int(words[2])))
        elif words[0] == "property":
            if not elements:
                raise ValueError("PLY property before any element")
            try:
                if words[1] == "list":
                    prop = _Property(words[4], _TYPES[words[3]], _TYPES[words[2]])
                else:
                    prop = _Property(words[2], _TYPES[words[1]])
            except (KeyError, IndexError):
                raise ValueError(f"PLY property line not understood: {raw!r}") from None
            elements[-1].properties.append(prop)
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"PLY format {fmt!r} is not supported")
    return fmt, elements, end.end()


def _read_ascii(body: bytes, elements: list[_Element]) -> list[dict[str, list | NDArray]]:
    lines = iter(body.decode("latin-1").splitlines())
    out = []
    for el in elements:
        rows = [next(lines).split() for _ in range(el.count)]
        values: dict[str, list | NDArray] = {}
        if all(p.count_dtype is None for p in el.properties):
            table = np.array(rows, dtype=np.float64).reshape(el.count, len(el.properties))
            for j, p in enumerate(el.properties):
                values[p.name] = table[:, j].astype(p.dtype)
        else:
            columns: dict[str, list] = {p.name: [] for p in el.properties}
            for row in rows:
                pos = 0
                for p in el.properties:
                    if p.count_dtype is None:
                        columns[p.name].append(float(row[pos]))
                        pos += 1
                    else:
                        n = int(row[pos])
                        columns[p.name].append([int(float(v)) for v in row[pos + 1 : pos + 1 + n]])
                        pos += 1 + n
            for p in el.properties:
                values[p.name] = columns[p.name] if p.count_dtype else np.array(columns[p.name]).astype(p.dtype)
        out.append(values)
    return out


def _read_binary(body: bytes, elements: list[_Element], order: str) -> list[dict[str, list | NDArray]]:
    pos = 0
    out = []
    for el in elements:
        values: dict[str, list | NDArray] = {}
        lists = [p for p in el.properties if p.count_dtype is not None]
        if not lists:
            dtype = np.dtype([(p.name, order + p.dtype) for p in el.properties])
            table = np.frombuffer(body, dtype, count=el.count, offset=pos)
            pos += dtype.itemsize * el.count
            for p in el.properties:
                values[p.name] = table[p.name].astype(p.dtype)
            out.append(values)
            continue
        # Fast path: every list has the length of the first row's.
        table = None
        if el.count:
            fields, probe = [], pos
            for p in el.properties:
                if p.count_dtype is None:
                    fields.append((p.name, order + p.dtype))
                    probe += np.dtype(p.dtype).itemsize
                else:
                    n = int(np.frombuffer(body, order + p.count_dtype, count=1, offset=probe)[0])
                    fields += [(f"{p.name}#n", order + p.count_dtype), (p.name, order + p.dtype, (n,))]
                    probe += np.dtype(p.count_dtype).itemsize + n * np.dtype(p.dtype).itemsize
            dtype = np.dtype(fields)
            if pos + dtype.itemsize * el.count <= len(body):
                candidate = np.frombuffer(body, dtype, count=el.count, offset=pos)
                if all(np.all(candidate[f"{p.name}#n"] == candidate[p.name].shape[-1]) for p in lists):
                    table = candidate
                    pos += dtype.itemsize * el.count
        if table is not None:
            for p in el.properties:
                values[p.name] = table[p.name].astype(p.dtype)
        else:  # lists of different lengths: row by row
            columns: dict[str, list] = {p.name: [] for p in el.properties}
            for _ in range(el.count):
                for p in el.properties:
                    if p.count_dtype is None:
                        columns[p.name].append(np.frombuffer(body, order + p.dtype, count=1, offset=pos)[0])
                        pos += np.dtype(p.dtype).itemsize
                    else:
                        n = int(np.frombuffer(body, order + p.count_dtype, count=1, offset=pos)[0])
                        pos += np.dtype(p.count_dtype).itemsize
                        columns[p.name].append(np.frombuffer(body, order + p.dtype, count=n, offset=pos).tolist())
                        pos += n * np.dtype(p.dtype).itemsize
            for p in el.properties:
                values[p.name] = columns[p.name] if p.count_dtype else np.array(columns[p.name]).astype(p.dtype)
        out.append(values)
    return out


def read(path: str | Path) -> Mesh:
    """Read a PLY file: one tri3 and/or one quad4 block, with point and cell data."""
    data = Path(path).read_bytes()
    fmt, elements, start = _header(data)
    body = data[start:]
    if fmt == "ascii":
        tables = _read_ascii(body, elements)
    else:
        tables = _read_binary(body, elements, "<" if fmt == "binary_little_endian" else ">")

    points = np.empty((0, 3))
    point_data: dict[str, NDArray] = {}
    blocks: list[CellBlock] = []
    for el, values in zip(elements, tables, strict=True):
        if el.name == "vertex":
            if "x" not in values or "y" not in values:
                raise ValueError("PLY vertex element has no x and y properties")
            coords = [np.asarray(values[c], dtype=np.float64) for c in "xyz" if c in values]
            points = np.column_stack(coords)
            for p in el.properties:
                if p.name in ("x", "y", "z"):
                    continue
                if p.count_dtype is not None:
                    warnings.warn(f"PLY: skipping vertex list property {p.name!r}", stacklevel=2)
                    continue
                point_data[p.name] = np.asarray(values[p.name])
        elif el.name == "face":
            blocks = _faces(el, values)
        else:
            warnings.warn(f"PLY: skipping element {el.name!r} ({el.count} rows)", stacklevel=2)
    return Mesh(points, blocks, point_data=_components(point_data))


def _faces(el: _Element, values: dict[str, list | NDArray]) -> list[CellBlock]:
    index = next((p for p in el.properties if p.name in _INDEX_NAMES and p.count_dtype), None)
    if index is None:
        raise ValueError("PLY face element has no vertex_indices list")
    rows = values[index.name]
    if isinstance(rows, np.ndarray):  # all the same length
        sizes = np.full(len(rows), rows.shape[1] if rows.ndim == 2 else 0)
        padded = rows.astype(np.int64)
    else:
        sizes = np.array([len(r) for r in rows], dtype=np.int64)
        padded = np.zeros((len(rows), max(sizes.tolist(), default=0)), np.int64)
        for i, r in enumerate(rows):
            padded[i, : len(r)] = r
    bad = np.setdiff1d(np.unique(sizes), [3, 4])
    if len(bad):
        raise ValueError(f"PLY faces of {int(bad[0])} vertices are not supported (only triangles and quads)")
    data: dict[str, NDArray] = {}
    for p in el.properties:
        if p is index:
            continue
        if p.count_dtype is not None:
            warnings.warn(f"PLY: skipping face list property {p.name!r}", stacklevel=3)
            continue
        data[p.name] = np.asarray(values[p.name])
    data = _components(data)
    blocks = []
    for size, name in ((3, "tri3"), (4, "quad4")):
        ids = np.flatnonzero(sizes == size)
        if len(ids):
            blocks.append(CellBlock(name, padded[ids, :size], {k: v[ids] for k, v in data.items()}))
    return blocks


def _components(data: dict[str, NDArray]) -> dict[str, NDArray]:
    """Properties ``name_0``, ``name_1``, ... (consecutive, as `write` stores an (n, k)
    array) back into one (n, k) array ``name``."""
    out: dict[str, NDArray] = {}
    keys = list(data)
    i = 0
    while i < len(keys):
        m = _COMPONENT.match(keys[i])
        if m and m.group(2) == "0":
            base, k = m.group(1), 1
            while i + k < len(keys) and keys[i + k] == f"{base}_{k}":
                k += 1
            if k > 1 and base not in data:
                out[base] = np.column_stack([data[keys[i + j]] for j in range(k)])
                i += k
                continue
        out[keys[i]] = data[keys[i]]
        i += 1
    return out


def _peak(a: NDArray) -> int:
    """Largest absolute value of a non-empty integer array."""
    return int(np.sort(np.abs(a), axis=None)[-1])


def _columns(data: dict[str, NDArray], rows: int, kind: str) -> list[tuple[str, NDArray]]:
    """[(property name, values)]: (n, k) arrays as ``name_0`` ... ``name_k-1``."""
    out = []
    for name, values in data.items():
        a = np.asarray(values)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        if a.dtype.kind == "i" and a.dtype.itemsize == 8:
            a = a.astype(np.int32) if a.size == 0 or _peak(a) < 2**31 else a.astype(np.float64)
        elif a.dtype.kind == "u" and a.dtype.itemsize == 8:
            a = a.astype(np.uint32) if a.size == 0 or _peak(a) < 2**32 else a.astype(np.float64)
        if f"{a.dtype.kind}{a.dtype.itemsize}" not in _NAMES or re.search(r"\s", name):
            warnings.warn(f"PLY: not writing {kind} data {name!r} ({a.dtype})", stacklevel=3)
            continue
        a = a.reshape(rows, -1)
        if a.shape[1] == 1:
            out.append((name, a[:, 0]))
        else:
            out += [(f"{name}_{j}", a[:, j]) for j in range(a.shape[1])]
    return out


def write(path: str | Path, mesh: Mesh, *, binary: bool = True) -> None:
    """Write the mesh's triangles and quads as PLY (binary little-endian, or ASCII).

    Only tri3 and quad4 blocks can be stored (anything else is an error, decision 2).
    Coordinates are written as double. Point data and cell data (on every block) become
    vertex and face properties; an (n, k) array becomes ``name_0`` ... ``name_k-1``, which
    the reader joins again. Sets are left out with a warning.
    """
    for b in mesh.blocks:
        if b.type not in ("tri3", "quad4"):
            raise ValueError(f"PLY holds tri3 and quad4 cells, not {b.type}; write only the surface blocks")
    if mesh.point_sets or mesh.cell_sets:
        warnings.warn("PLY has no sets; point and cell sets are not written", stacklevel=2)
    pts = mesh.points if mesh.points.shape[1] == 3 else np.column_stack([mesh.points, np.zeros(len(mesh.points))])
    n_faces = sum(len(b) for b in mesh.blocks)
    vertex_props = [("x", pts[:, 0]), ("y", pts[:, 1]), ("z", pts[:, 2])]
    vertex_props += _columns(dict(mesh.point_data), len(pts), "point")
    shared = [
        k for k in (mesh.blocks[0].cell_data if mesh.blocks else {}) if all(k in b.cell_data for b in mesh.blocks)
    ]
    dropped = {k for b in mesh.blocks for k in b.cell_data} - set(shared)
    if dropped:
        warnings.warn(f"PLY: cell data {sorted(dropped)} is not on every block; not written", stacklevel=2)
    face_data = {k: np.concatenate([np.asarray(b.cell_data[k]) for b in mesh.blocks]) for k in shared}
    face_props = _columns(face_data, n_faces, "cell")

    header = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0", "comment written by meshferry"]
    header.append(f"element vertex {len(pts)}")
    header += [f"property {_NAMES[f'{v.dtype.kind}{v.dtype.itemsize}']} {n}" for n, v in vertex_props]
    header.append(f"element face {n_faces}")
    header.append("property list uchar int vertex_indices")
    header += [f"property {_NAMES[f'{v.dtype.kind}{v.dtype.itemsize}']} {n}" for n, v in face_props]
    header.append("end_header")
    head = ("\n".join(header) + "\n").encode("latin-1")

    if binary:
        vdtype = np.dtype([(n, "<" + v.dtype.str[1:]) for n, v in vertex_props])
        vtable = np.empty(len(pts), vdtype)
        for n, v in vertex_props:
            vtable[n] = v
        parts = [head, vtable.tobytes()]
        start = 0
        for b in mesh.blocks:  # one run per block: same list length within it
            k = b.cell_type.nodes
            fields = [("n", "u1"), ("v", "<i4", (k,))] + [(n, "<" + v.dtype.str[1:]) for n, v in face_props]
            ftable = np.empty(len(b), np.dtype(fields))
            ftable["n"] = k
            ftable["v"] = b.cells
            for n, v in face_props:
                ftable[n] = v[start : start + len(b)]
            parts.append(ftable.tobytes())
            start += len(b)
        Path(path).write_bytes(b"".join(parts))
        return

    def fmt(v) -> str:
        return repr(float(v)) if isinstance(v, float) else str(v)

    lines = [" ".join(fmt(v) for v in row) for row in zip(*(v.tolist() for _, v in vertex_props), strict=True)]
    start = 0
    for b in mesh.blocks:
        extra = [v[start : start + len(b)].tolist() for _, v in face_props]
        for i, cell in enumerate(b.cells.tolist()):
            lines.append(" ".join([str(len(cell)), *map(str, cell), *(fmt(e[i]) for e in extra)]))
        start += len(b)
    Path(path).write_bytes(head + ("\n".join(lines) + "\n").encode("latin-1"))
