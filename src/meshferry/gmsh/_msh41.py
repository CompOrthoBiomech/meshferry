"""Gmsh MSH 4.1 reader (ASCII and binary).

Format: "MSH file format" in the Gmsh reference manual (gmsh.info/doc/texinfo/gmsh.html).
Sections read: $MeshFormat, $PhysicalNames, $Entities, $Nodes, $Elements. Others
($Periodic, $NodeData, $Parametrizations, ...) are skipped; $PartitionedEntities is refused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..cells import BY_GMSH
from ..mesh import CellBlock, Mesh
from ..node_order import reorder

_SECTION = re.compile(rb"\$(\w+)\r?\n")
_NAME = re.compile(r'^\s*(\d+)\s+(-?\d+)\s+"(.*)"\s*$')


class _Tokens:
    """Numbers of an ASCII section, in order."""

    def __init__(self, text: str) -> None:
        self.tokens = text.split()
        self.pos = 0

    def _take(self, n: int, dtype) -> NDArray:
        chunk = self.tokens[self.pos : self.pos + n]
        if len(chunk) != n:
            raise ValueError("MSH file ends in the middle of a section")
        self.pos += n
        return np.array(chunk, dtype=dtype)

    def ints(self, n: int) -> NDArray[np.int64]:
        return self._take(n, np.int64)

    sizes = ints

    def doubles(self, n: int) -> NDArray[np.float64]:
        return self._take(n, np.float64)


class _Binary:
    """Numbers of a binary section: int is 4 bytes, size_t `size` bytes, double 8."""

    def __init__(self, buf: bytes, pos: int, size: int, order: str) -> None:
        self.buf, self.pos = buf, pos
        self.int = np.dtype(f"{order}i4")
        self.size_t = np.dtype(f"{order}u{size}")
        self.double = np.dtype(f"{order}f8")

    def _take(self, n: int, dtype: np.dtype) -> NDArray:
        end = self.pos + n * dtype.itemsize
        if end > len(self.buf):
            raise ValueError("MSH file ends in the middle of a section")
        out = np.frombuffer(self.buf, dtype=dtype, count=n, offset=self.pos)
        self.pos = end
        return out.astype(np.int64 if dtype.kind in "iu" else np.float64)

    def ints(self, n: int) -> NDArray[np.int64]:
        return self._take(n, self.int)

    def sizes(self, n: int) -> NDArray[np.int64]:
        return self._take(n, self.size_t)

    def doubles(self, n: int) -> NDArray[np.float64]:
        return self._take(n, self.double)


@dataclass
class _ElementBlock:
    dim: int
    entity: int
    gmsh_type: int
    tags: NDArray[np.int64]
    nodes: NDArray[np.int64]  # (n, nodes per element), node tags, Gmsh order


@dataclass
class _File:
    names: dict[tuple[int, int], str] = field(default_factory=dict)
    # (entity dim, entity tag) -> physical tags of that entity
    physical: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    node_tags: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, np.int64))
    coords: NDArray[np.float64] = field(default_factory=lambda: np.empty((0, 3)))
    elements: list[_ElementBlock] = field(default_factory=list)


def _entities(r: _Tokens | _Binary, f: _File) -> None:
    counts = r.sizes(4)
    for dim, count in enumerate(counts):
        for _ in range(int(count)):
            tag = int(r.ints(1)[0])
            r.doubles(3 if dim == 0 else 6)  # point coordinates / bounding box
            n_phys = int(r.sizes(1)[0])
            f.physical[(dim, tag)] = r.ints(n_phys).tolist()
            if dim > 0:
                r.ints(int(r.sizes(1)[0]))  # bounding entities


def _nodes(r: _Tokens | _Binary, f: _File) -> None:
    n_blocks, n_nodes, _, _ = (int(v) for v in r.sizes(4))
    tags, coords = [], []
    for _ in range(n_blocks):
        entity_dim, _, parametric = (int(v) for v in r.ints(3))
        n = int(r.sizes(1)[0])
        tags.append(r.sizes(n))
        width = 3 + (entity_dim if parametric else 0)
        coords.append(r.doubles(n * width).reshape(n, width)[:, :3])
    f.node_tags = np.concatenate(tags) if tags else np.empty(0, np.int64)
    f.coords = np.concatenate(coords) if coords else np.empty((0, 3))
    if len(f.node_tags) != n_nodes:
        raise ValueError(f"$Nodes says {n_nodes} nodes but has {len(f.node_tags)}")


def _elements(r: _Tokens | _Binary, f: _File) -> None:
    n_blocks, n_elements, _, _ = (int(v) for v in r.sizes(4))
    total = 0
    for _ in range(n_blocks):
        dim, entity, gmsh_type = (int(v) for v in r.ints(3))
        n = int(r.sizes(1)[0])
        if gmsh_type not in BY_GMSH:
            raise ValueError(f"Gmsh element type {gmsh_type} (entity {dim}:{entity}) is not supported")
        k = BY_GMSH[gmsh_type].nodes
        data = r.sizes(n * (1 + k)).reshape(n, 1 + k)
        f.elements.append(_ElementBlock(dim, entity, gmsh_type, data[:, 0].copy(), data[:, 1:].copy()))
        total += n
    if total != n_elements:
        raise ValueError(f"$Elements says {n_elements} elements but has {total}")


def _physical_names(text: str, f: _File) -> None:
    lines = [line for line in text.splitlines() if line.strip()]
    for line in lines[1:]:
        m = _NAME.match(line)
        if not m:
            raise ValueError(f"cannot read $PhysicalNames line {line!r}")
        f.names[(int(m.group(1)), int(m.group(2)))] = m.group(3)


_PARSERS = {"Entities": _entities, "Nodes": _nodes, "Elements": _elements}


def _parse(buf: bytes) -> _File:
    m = _SECTION.match(buf.lstrip())
    if not m or m.group(1) != b"MeshFormat":
        raise ValueError("not a Gmsh MSH file (no $MeshFormat at the start)")
    start = len(buf) - len(buf.lstrip())
    pos = start + m.end()
    eol = buf.index(b"\n", pos)
    version, file_type, data_size = buf[pos:eol].decode().split()
    if version != "4.1":
        raise ValueError(f"MSH {version} is not supported; meshferry reads MSH 4.1 (gmsh -format msh41)")
    binary = file_type == "1"
    order = "<"
    pos = eol + 1
    if binary:
        if int.from_bytes(buf[pos : pos + 4], "little") != 1:
            order = ">"
        pos += 4
    pos = buf.index(b"$EndMeshFormat", pos) + len(b"$EndMeshFormat")

    f = _File()
    while True:
        m = _SECTION.search(buf, pos)
        if not m:
            break
        name = m.group(1).decode()
        body = m.end()
        end_tag = f"$End{name}".encode()
        if name == "PartitionedEntities":
            raise ValueError("partitioned MSH files are not supported")
        if name == "PhysicalNames":  # always text, also in binary files
            end = buf.index(end_tag, body)
            _physical_names(buf[body:end].decode(), f)
        elif name in _PARSERS and binary:
            reader = _Binary(buf, body, int(data_size), order)
            _PARSERS[name](reader, f)
            end = reader.pos
            while buf[end : end + 1] in (b"\n", b"\r"):
                end += 1
            if not buf.startswith(end_tag, end):
                raise ValueError(f"${name} does not end where its contents say it should")
        elif name in _PARSERS:
            end = buf.index(end_tag, body)
            tokens = _Tokens(buf[body:end].decode())
            _PARSERS[name](tokens, f)
            if tokens.pos != len(tokens.tokens):
                raise ValueError(f"${name} has {len(tokens.tokens) - tokens.pos} numbers more than it describes")
        else:
            end = buf.index(end_tag, body)  # a section meshferry does not read
        pos = end + len(end_tag)
    return f


def _name(f: _File, dim: int, tag: int) -> str:
    return f.names.get((dim, tag)) or f"physical_{dim}_{tag}"


def read(path: str | Path) -> Mesh:
    """Read a Gmsh MSH 4.1 file (ASCII or binary).

    - One cell block per element type, in order of first appearance; connectivity in
      FEBio node order.
    - ``point_data["id"]``: Gmsh node tags; ``cell_data["id"]``: element tags;
      ``cell_data["gmsh:entity"]``: the entity each element belongs to.
    - Each physical group is a cell set, named by its physical name (``physical_<dim>_<tag>``
      if unnamed; groups of different dimensions with the same name are merged). Physical
      groups of points are also point sets.
    """
    f = _parse(Path(path).read_bytes())

    order = np.argsort(f.node_tags, kind="stable")
    sorted_tags = f.node_tags[order]
    if len(sorted_tags) > 1 and np.any(sorted_tags[1:] == sorted_tags[:-1]):
        raise ValueError("$Nodes has repeated node tags")

    def node_index(tags: NDArray[np.int64]) -> NDArray[np.int64]:
        i = np.searchsorted(sorted_tags, tags)
        i[i == len(sorted_tags)] = 0
        bad = sorted_tags[i] != tags if len(sorted_tags) else np.ones(tags.shape, bool)
        if np.any(bad):
            raise ValueError(f"elements refer to node tag {int(tags[bad][0])}, which is not in $Nodes")
        return order[i]

    by_type: dict[int, list[_ElementBlock]] = {}
    for e in f.elements:
        by_type.setdefault(e.gmsh_type, []).append(e)
    blocks, entities, dims = [], [], []
    for gmsh_type, parts in by_type.items():
        ct = BY_GMSH[gmsh_type]
        nodes = np.concatenate([p.nodes for p in parts])
        cells = reorder(node_index(nodes), ct.name, "gmsh") if ct.dimension > 0 else node_index(nodes)
        entity = np.concatenate([np.full(len(p.tags), p.entity, np.int64) for p in parts])
        tags = np.concatenate([p.tags for p in parts])
        blocks.append(CellBlock(ct.name, cells, {"id": tags, "gmsh:entity": entity}))
        entities.append(entity)
        dims.append(ct.dimension)

    groups: dict[tuple[int, int], list[int]] = {}
    for (dim, entity), tags in f.physical.items():
        for tag in tags:
            groups.setdefault((dim, abs(tag)), []).append(entity)
    cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
    point_sets: dict[str, NDArray[np.int64]] = {}
    for (dim, tag), members in sorted(groups.items()):
        name = _name(f, dim, tag)
        sets = cell_sets.setdefault(name, {})
        for b, (block_dim, entity) in enumerate(zip(dims, entities, strict=True)):
            if block_dim != dim:
                continue
            ids = np.flatnonzero(np.isin(entity, members))
            if len(ids):
                sets[b] = np.union1d(sets[b], ids) if b in sets else ids
        if dim == 0:
            pts = [blocks[b].cells[ids].ravel() for b, ids in sets.items() if dims[b] == 0]
            if pts:
                point_sets[name] = np.union1d(point_sets.get(name, np.empty(0, np.int64)), np.concatenate(pts))
    return Mesh(
        points=f.coords,
        blocks=blocks,
        point_data={"id": f.node_tags},
        point_sets=point_sets,
        cell_sets={k: v for k, v in cell_sets.items() if v},
    )
