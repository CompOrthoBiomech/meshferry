"""VTU (VTK XML UnstructuredGrid) writer."""

from __future__ import annotations

import base64
import lzma
import zlib
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray

from ..mesh import Mesh
from ..node_order import reorder
from ._read import SET_PREFIX

_NAMES = {
    "i1": "Int8",
    "u1": "UInt8",
    "i2": "Int16",
    "u2": "UInt16",
    "i4": "Int32",
    "u4": "UInt32",
    "i8": "Int64",
    "u8": "UInt64",
    "f4": "Float32",
    "f8": "Float64",
}
_COMPRESSORS = {
    "zlib": ("vtkZLibDataCompressor", zlib.compress),
    "lzma": ("vtkLZMADataCompressor", lzma.compress),
}
_BLOCK = 32768  # VTK's default compression block size
_HEADER = np.dtype("<u8")


def _vtk_array(name: str, values: NDArray, rows: int) -> tuple[str, NDArray, int]:
    """(VTK type name, little-endian flat values, components)."""
    a = np.asarray(values)
    if a.dtype == np.bool_:
        a = a.astype(np.uint8)
    key = f"{a.dtype.kind}{a.dtype.itemsize}"
    if key not in _NAMES:
        raise ValueError(f"array {name!r}: dtype {a.dtype} cannot be written to VTU")
    if len(a) != rows:
        raise ValueError(f"array {name!r}: {len(a)} rows, expected {rows}")
    components = int(np.prod(a.shape[1:], dtype=np.int64)) if a.ndim > 1 else 1
    return (
        _NAMES[key],
        np.ascontiguousarray(a.reshape(rows, -1) if a.ndim > 1 else a, a.dtype.newbyteorder("<")),
        components,
    )


class _Writer:
    def __init__(self, encoding: str, compression: str | None) -> None:
        self.encoding = encoding
        self.compressor = _COMPRESSORS[compression] if compression else None
        self.appended: list[bytes] = []
        self.offset = 0

    def _blob(self, raw: bytes) -> tuple[bytes, bytes]:
        """(header, data) for binary and appended formats."""
        if self.compressor is None:
            return np.array([len(raw)], _HEADER).tobytes(), raw
        compress = self.compressor[1]
        chunks = [compress(raw[i : i + _BLOCK]) for i in range(0, len(raw), _BLOCK)]
        last = len(raw) - _BLOCK * (len(chunks) - 1) if chunks else 0
        header = np.array([len(chunks), _BLOCK, last, *map(len, chunks)], _HEADER)
        return header.tobytes(), b"".join(chunks)

    def data_array(self, name: str | None, vtk_type: str, values: NDArray, components: int, indent: str) -> str:
        attrs = f'type="{vtk_type}"' + (f" Name={quoteattr(name)}" if name is not None else "")
        if components > 1:
            attrs += f' NumberOfComponents="{components}"'
        if self.encoding == "ascii":
            flat = values.ravel().tolist()
            text = " ".join(map(repr, flat)) if values.dtype.kind == "f" else " ".join(map(str, flat))
            return f'{indent}<DataArray {attrs} format="ascii">\n{indent}  {text}\n{indent}</DataArray>\n'
        header, data = self._blob(values.tobytes())
        if self.encoding == "binary":
            text = (base64.b64encode(header) + base64.b64encode(data)).decode()
            return f'{indent}<DataArray {attrs} format="binary">\n{indent}  {text}\n{indent}</DataArray>\n'
        self.appended.append(header + data)
        offset, self.offset = self.offset, self.offset + len(header) + len(data)
        return f'{indent}<DataArray {attrs} format="appended" offset="{offset}"/>\n'


def write(
    path: str | Path,
    mesh: Mesh,
    *,
    encoding: Literal["binary", "appended", "ascii"] = "binary",
    compression: Literal["zlib", "lzma"] | None = "zlib",
) -> None:
    """Write `mesh` as a VTU file.

    - `encoding`: "binary" (base64 inside the XML; the default), "appended" (raw bytes after
      the XML: smallest, fastest) or "ascii". `compression` ("zlib", "lzma" or None)
      applies to the binary encodings.
    - Cells are written block by block, in VTK node order.
    - Point data and cell data are written as arrays. Cell data on some blocks only is
      filled on the others with NaN (floats), -1 (signed integers) or 0 (unsigned, bool). Point and cell sets become UInt8 arrays ``set:<name>``
      (1 = member), which the reader turns back into sets and ParaView can threshold.
    """
    if encoding not in ("binary", "appended", "ascii"):
        raise ValueError(f"encoding {encoding!r}: use 'binary', 'appended' or 'ascii'")
    if compression is not None and compression not in _COMPRESSORS:
        raise ValueError(f"compression {compression!r}: use 'zlib', 'lzma' or None")
    w = _Writer(encoding, None if encoding == "ascii" else compression)

    points = mesh.points
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])
    n_points, n_cells = len(points), sum(len(b) for b in mesh.blocks)

    conn = [(reorder(b.cells, b.type, "febio", "vtk") if b.dimension > 0 else b.cells).ravel() for b in mesh.blocks]
    connectivity = np.concatenate(conn).astype("<i8") if conn else np.empty(0, "<i8")
    sizes = np.concatenate([np.full(len(b), b.cell_type.nodes) for b in mesh.blocks]) if mesh.blocks else []
    offsets = np.cumsum(sizes, dtype=np.int64).astype("<i8")
    types = np.concatenate([np.full(len(b), b.cell_type.vtk) for b in mesh.blocks]).astype("u1") if mesh.blocks else []
    types = np.asarray(types, dtype="u1")

    point_arrays = dict(mesh.point_data)
    for name, ids in mesh.point_sets.items():
        _add_set(point_arrays, name, ids, n_points, "point")
    cell_arrays = _cell_arrays(mesh)
    for name, members in mesh.cell_sets.items():
        mask = np.zeros(n_cells, np.uint8)
        starts = np.cumsum([0, *(len(b) for b in mesh.blocks)])
        for b, ids in members.items():
            mask[starts[b] + np.asarray(ids, dtype=np.int64)] = 1
        _add_set(cell_arrays, name, np.flatnonzero(mask), n_cells, "cell")

    i4 = "        "
    body = [f'    <Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">\n']
    for section, arrays, rows in (("PointData", point_arrays, n_points), ("CellData", cell_arrays, n_cells)):
        if arrays:
            body.append(f"      <{section}>\n")
            for name, values in arrays.items():
                body.append(w.data_array(name, *_vtk_array(name, values, rows), i4))
            body.append(f"      </{section}>\n")
    body.append("      <Points>\n")
    body.append(w.data_array("Points", "Float64", np.ascontiguousarray(points, "<f8"), 3, i4))
    body.append("      </Points>\n      <Cells>\n")
    body.append(w.data_array("connectivity", "Int64", connectivity, 1, i4))
    body.append(w.data_array("offsets", "Int64", offsets, 1, i4))
    body.append(w.data_array("types", "UInt8", types, 1, i4))
    body.append("      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n")

    compressor = f' compressor="{w.compressor[0]}"' if w.compressor else ""
    head = (
        '<?xml version="1.0"?>\n'
        f'<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64"{compressor}>\n'
        "  <UnstructuredGrid>\n"
    )
    out = [head.encode(), "".join(body).encode()]
    if w.appended:
        out += [b'  <AppendedData encoding="raw">\n   _', *w.appended, b"\n  </AppendedData>\n"]
    out.append(b"</VTKFile>\n")
    Path(path).write_bytes(b"".join(out))


def _add_set(arrays: dict, name: str, ids: NDArray, rows: int, kind: str) -> None:
    key = SET_PREFIX + name
    if key in arrays:
        raise ValueError(f"{kind} set {name!r}: there is already {kind} data named {key!r}")
    mask = np.zeros(rows, np.uint8)
    mask[np.asarray(ids, dtype=np.int64)] = 1
    arrays[key] = mask


def _fill(dtype: np.dtype):
    """Value for cells of blocks without an array: NaN, -1 (signed), 0 (unsigned, bool)."""
    if dtype.kind in "fc":
        return np.nan
    return -1 if dtype.kind == "i" else 0


def _cell_arrays(mesh: Mesh) -> dict[str, NDArray]:
    names = dict.fromkeys(k for b in mesh.blocks for k in b.cell_data)
    arrays = {}
    for name in names:
        present = [np.asarray(b.cell_data[name]) for b in mesh.blocks if name in b.cell_data]
        if len({p.shape[1:] for p in present}) > 1:
            raise ValueError(f"cell data {name!r} has different components in different blocks")
        dtype = np.result_type(*present)
        tail = present[0].shape[1:]
        parts = [
            np.asarray(b.cell_data[name]) if name in b.cell_data else np.full((len(b), *tail), _fill(dtype), dtype)
            for b in mesh.blocks
        ]
        arrays[name] = np.concatenate(parts)
    return arrays
