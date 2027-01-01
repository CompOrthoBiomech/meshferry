"""VTU (VTK XML UnstructuredGrid) reader.

Format: "VTK File Formats", XML section (docs.vtk.org/en/latest/vtk_file_formats/). Reads
every data layout VTK writes: ASCII, inline binary (base64), appended raw or base64;
uncompressed, zlib or lzma (LZ4 is refused: not in the standard library); UInt32 or
UInt64 headers; either byte order; several pieces (concatenated).

Each binary array is decoded to the length its own header gives, never through to the
end of the appended data (meshio's bug on Python >= 3.13.13).
"""

from __future__ import annotations

import base64
import lzma
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..cells import BY_VTK
from ..mesh import CellBlock, Mesh
from ..node_order import reorder

SET_PREFIX = "set:"  # integer arrays named set:<name> hold point/cell sets (meshferry's writer)

_TYPES = {
    "Int8": "i1",
    "UInt8": "u1",
    "Int16": "i2",
    "UInt16": "u2",
    "Int32": "i4",
    "UInt32": "u4",
    "Int64": "i8",
    "UInt64": "u8",
    "Float32": "f4",
    "Float64": "f8",
}
_DECOMPRESS = {"vtkZLibDataCompressor": zlib.decompress, "vtkLZMADataCompressor": lzma.decompress}
_B64_PIECE = re.compile(rb"[^=]*=*")


def _b64(text: bytes) -> bytes:
    """Decode base64 that may be several padded streams one after another (VTK encodes
    header and data separately)."""
    text = b"".join(text.split())
    return b"".join(base64.b64decode(p) for p in _B64_PIECE.findall(text) if p)


@dataclass
class _Layout:
    order: str  # "<" or ">"
    header: np.dtype
    compressor: str | None
    appended: bytes | None  # appended data (raw bytes, or base64 text)
    appended_base64: bool
    extents: dict[int, int]  # appended offset -> end of that array's data

    def _take(self, blob: bytes, pos: int, n: int, what: str) -> bytes:
        if pos + n > len(blob):
            raise ValueError(f"{what}: data ends {pos + n - len(blob)} bytes short")
        return blob[pos : pos + n]

    def payload(self, blob: bytes, what: str) -> bytes:
        """The array bytes from a (decoded) header + data blob, to the header's length."""
        h = self.header.itemsize
        if self.compressor is None:
            (n,) = np.frombuffer(self._take(blob, 0, h, what), self.header)
            return self._take(blob, h, int(n), what)
        n_blocks, block, last = (int(v) for v in np.frombuffer(self._take(blob, 0, 3 * h, what), self.header))
        sizes = np.frombuffer(self._take(blob, 3 * h, n_blocks * h, what), self.header).astype(np.int64)
        pos = (3 + n_blocks) * h
        try:
            decompress = _DECOMPRESS[self.compressor]
        except KeyError:
            raise ValueError(f"compressor {self.compressor} is not supported (zlib and lzma are)") from None
        out = []
        for size in sizes.tolist():
            out.append(decompress(self._take(blob, pos, size, what)))
            pos += size
        data = b"".join(out)
        expected = block * (n_blocks - 1) + (last or block) if n_blocks else 0
        if len(data) != expected:
            raise ValueError(f"{what}: {len(data)} bytes after decompression, header says {expected}")
        return data

    def array(self, el: ET.Element, count: int | None = None) -> NDArray:
        """A DataArray's values, flat."""
        name = el.get("Name", "")
        what = f"DataArray {name!r}" if name else "DataArray"
        vtk_type = el.get("type", "")
        if vtk_type not in _TYPES:
            raise ValueError(f"{what}: type {vtk_type!r} is not supported")
        dtype = np.dtype(self.order + _TYPES[vtk_type])
        fmt = el.get("format", "ascii")
        if fmt == "ascii":
            values = np.array((el.text or "").split(), dtype=dtype.newbyteorder("="))
        elif fmt == "binary":
            values = np.frombuffer(self.payload(_b64((el.text or "").encode()), what), dtype)
        elif fmt == "appended":
            if self.appended is None:
                raise ValueError(f"{what} is appended but the file has no AppendedData")
            start = int(el.get("offset", "0"))
            blob = self.appended[start : self.extents[start]]
            values = np.frombuffer(self.payload(_b64(blob) if self.appended_base64 else blob, what), dtype)
        else:
            raise ValueError(f"{what}: format {fmt!r} is not supported")
        if count is not None and len(values) != count:
            raise ValueError(f"{what}: {len(values)} values, expected {count}")
        return values.astype(dtype.newbyteorder("="), copy=False)

    def shaped(self, el: ET.Element, rows: int) -> NDArray:
        k = int(el.get("NumberOfComponents", "1"))
        values = self.array(el, rows * k)
        return values.reshape(rows, k) if k > 1 else values


def _split_appended(buf: bytes) -> tuple[bytes, bytes | None, bool]:
    """(XML without the appended data, the appended data, whether it is base64)."""
    start = buf.find(b"<AppendedData")
    if start < 0:
        return buf, None, False
    tag_end = buf.index(b">", start)
    encoding = re.search(rb'encoding\s*=\s*"(\w+)"', buf[start:tag_end])
    base64_text = not encoding or encoding.group(1) == b"base64"
    data_start = buf.index(b"_", tag_end) + 1
    data_end = buf.rindex(b"</AppendedData>")
    xml = buf[:start] + b"<AppendedData/>" + buf[data_end + len(b"</AppendedData>") :]
    return xml, buf[data_start:data_end], base64_text


def _layout(root: ET.Element, appended: bytes | None, base64_text: bool) -> _Layout:
    header = {"UInt32": "u4", "UInt64": "u8"}[root.get("header_type", "UInt32")]
    order = ">" if root.get("byte_order", "LittleEndian") == "BigEndian" else "<"
    offsets = sorted({int(el.get("offset", "0")) for el in root.iter("DataArray") if el.get("format") == "appended"})
    if appended is not None and base64_text:
        appended = appended.rstrip()
    end = len(appended) if appended is not None else 0
    extents = dict(zip(offsets, [*offsets[1:], end], strict=False))
    return _Layout(order, np.dtype(order + header), root.get("compressor"), appended, base64_text, extents)


def _by_name(parent: ET.Element | None) -> dict[str, ET.Element]:
    return {} if parent is None else {el.get("Name", ""): el for el in parent.findall("DataArray")}


def read(path: str | Path) -> Mesh:
    """Read a VTU file.

    - Cells are grouped by type into blocks (in order of first appearance), keeping their
      file order within a type; connectivity in FEBio node order.
    - Point and cell data arrays keep their names; (n,) for one component, (n, k) else.
      Integer arrays named ``set:<name>`` (as meshferry writes sets) become point or
      cell sets of their nonzero entries instead.
    """
    xml, appended, base64_text = _split_appended(Path(path).read_bytes())
    root = ET.fromstring(xml)
    if root.tag != "VTKFile" or root.get("type") != "UnstructuredGrid":
        raise ValueError(f"not a VTU file (VTKFile type {root.get('type')!r}, expected 'UnstructuredGrid')")
    layout = _layout(root, appended, base64_text)
    pieces = root.findall("./UnstructuredGrid/Piece")
    if not pieces:
        raise ValueError("VTU file has no Piece")

    points, conn, offsets, types = [], [], [], []
    point_data: dict[str, list[NDArray]] = {}
    cell_data: dict[str, list[NDArray]] = {}
    n_points = n_conn = 0
    for piece in pieces:
        n_p, n_c = int(piece.get("NumberOfPoints", "0")), int(piece.get("NumberOfCells", "0"))
        pts = piece.find("Points/DataArray")
        points.append(layout.shaped(pts, n_p) if pts is not None else np.empty((0, 3)))
        cells = _by_name(piece.find("Cells"))
        if n_c:
            for name in ("connectivity", "offsets", "types"):
                if name not in cells:
                    raise ValueError(f"VTU piece has cells but no {name} array")
            c = layout.array(cells["connectivity"]).astype(np.int64)
            o = layout.array(cells["offsets"]).astype(np.int64)
            if len(o) == n_c + 1 and o[0] == 0:
                o = o[1:]
            if len(o) != n_c:
                raise ValueError(f"VTU offsets: {len(o)} values for {n_c} cells")
            if o[-1] != len(c) or np.any(np.diff(o, prepend=0) < 0):
                raise ValueError(f"VTU offsets do not fit the connectivity ({len(c)} values)")
            conn.append(c + n_points)
            offsets.append(o + n_conn)
            types.append(layout.array(cells["types"], n_c).astype(np.int64))
            n_conn += len(c)
        for store, section, rows in ((point_data, "PointData", n_p), (cell_data, "CellData", n_c)):
            for name, el in _by_name(piece.find(section)).items():
                store.setdefault(name, []).append(layout.shaped(el, rows))
        n_points += n_p

    xyz = np.concatenate(points).astype(np.float64) if points else np.empty((0, 3))
    point_arrays = {k: np.concatenate(v) for k, v in point_data.items() if len(v) == len(pieces)}
    cell_arrays = {k: np.concatenate(v) for k, v in cell_data.items() if len(v) == len(pieces)}
    all_types = np.concatenate(types) if types else np.empty(0, np.int64)
    conn_all = np.concatenate(conn) if conn else np.empty(0, np.int64)
    ends = np.concatenate(offsets) if offsets else np.empty(0, np.int64)
    starts = np.concatenate([[0], ends[:-1]]) if len(ends) else ends

    blocks: list[CellBlock] = []
    cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
    set_arrays = {k: v for k, v in cell_arrays.items() if _is_set(k, v)}
    for vtk_type in dict.fromkeys(all_types.tolist()):
        if vtk_type not in BY_VTK:
            raise ValueError(f"VTK cell type {vtk_type} is not supported")
        ct = BY_VTK[vtk_type]
        ids = np.flatnonzero(all_types == vtk_type)
        lengths = ends[ids] - starts[ids]
        if np.any(lengths != ct.nodes):
            raise ValueError(f"VTK cell type {vtk_type} ({ct.name}) cells must have {ct.nodes} points")
        cells = conn_all[starts[ids][:, None] + np.arange(ct.nodes)]
        if ct.dimension > 0:
            cells = reorder(cells, ct.name, "vtk")
        data = {k: v[ids] for k, v in cell_arrays.items() if k not in set_arrays}
        for name, mask in set_arrays.items():
            members = np.flatnonzero(mask[ids])
            if len(members):
                cell_sets.setdefault(name[len(SET_PREFIX) :], {})[len(blocks)] = members
        blocks.append(CellBlock(ct.name, cells, data))

    point_sets = {k[len(SET_PREFIX) :]: np.flatnonzero(v) for k, v in point_arrays.items() if _is_set(k, v)}
    return Mesh(
        points=xyz,
        blocks=blocks,
        point_data={k: v for k, v in point_arrays.items() if not _is_set(k, v)},
        point_sets=point_sets,
        cell_sets=cell_sets,
    )


def _is_set(name: str, values: NDArray) -> bool:
    return name.startswith(SET_PREFIX) and values.ndim == 1 and np.issubdtype(values.dtype, np.integer)
