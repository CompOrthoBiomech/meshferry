"""Write the VTU test fixtures with VTK, and what VTK's reader says is in them.

    python make_fixtures.py      (needs vtk; writes *.vtu and *.json next to this file)

One mesh of every cell type meshferry knows, built by VTK itself (vtkCellTypeSource; a
vertex by hand), cells shuffled so types interleave, with point and cell data. It is
written with each of VTK's encodings: ASCII, inline binary, appended raw and base64; no
compression, zlib, lzma (and LZ4, which meshferry refuses); UInt32 and UInt64 headers;
small compression blocks so arrays span several; big-endian; two pieces (VTK repeats the
whole grid in each, as the data is not streamed); Int32 connectivity and offsets.
expected.json holds what vtkXMLUnstructuredGridReader reads back: "mixed" for every file
that reads back as the ASCII one does (checked here), and entries for files that do not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import vtk
from vtkmodules.util import numpy_support as ns

HERE = Path(__file__).parent

TYPES = [
    vtk.VTK_LINE,
    vtk.VTK_QUADRATIC_EDGE,
    vtk.VTK_TRIANGLE,
    vtk.VTK_QUADRATIC_TRIANGLE,
    vtk.VTK_QUAD,
    vtk.VTK_QUADRATIC_QUAD,
    vtk.VTK_BIQUADRATIC_QUAD,
    vtk.VTK_TETRA,
    vtk.VTK_QUADRATIC_TETRA,
    vtk.VTK_PYRAMID,
    vtk.VTK_WEDGE,
    vtk.VTK_QUADRATIC_WEDGE,
    vtk.VTK_HEXAHEDRON,
    vtk.VTK_QUADRATIC_HEXAHEDRON,
    vtk.VTK_TRIQUADRATIC_HEXAHEDRON,
]


def build() -> vtk.vtkUnstructuredGrid:
    append = vtk.vtkAppendFilter()
    for i, t in enumerate(TYPES):
        src = vtk.vtkCellTypeSource()
        src.SetCellType(t)
        src.SetBlocksDimensions(1, 1, 1)
        move = vtk.vtkTransform()
        move.Translate(2.0 * i, 0.5 * (i % 3), 0.25 * (i % 2))
        move.Scale(1.0, 1.5, 0.75)
        tf = vtk.vtkTransformFilter()
        tf.SetTransform(move)
        tf.SetInputConnection(src.GetOutputPort())
        append.AddInputConnection(tf.GetOutputPort())
    append.Update()
    grid = append.GetOutput()

    # Shuffle the cells (types interleave) and add a vertex cell.
    rng = np.random.default_rng(7)
    order = rng.permutation(grid.GetNumberOfCells())
    out = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    points.DeepCopy(grid.GetPoints())
    out.SetPoints(points)
    out.Allocate(len(order) + 1)
    for c in order.tolist()[:5]:
        out.InsertNextCell(grid.GetCellType(c), grid.GetCell(c).GetPointIds())
    vertex = vtk.vtkIdList()
    vertex.InsertNextId(0)
    out.InsertNextCell(vtk.VTK_VERTEX, vertex)
    for c in order.tolist()[5:]:
        out.InsertNextCell(grid.GetCellType(c), grid.GetCell(c).GetPointIds())

    xyz = ns.vtk_to_numpy(out.GetPoints().GetData())
    n, m = out.GetNumberOfPoints(), out.GetNumberOfCells()
    add(out.GetPointData(), "temperature", xyz @ [1.0, 2.0, 3.0])
    add(out.GetPointData(), "displacement", (0.01 * xyz).astype(np.float32))
    add(out.GetPointData(), "id", np.arange(101, 101 + n, dtype=np.int64))
    add(out.GetCellData(), "region", np.arange(m, dtype=np.int32) % 4)
    add(out.GetCellData(), "stress", np.arange(9 * m, dtype=np.float64).reshape(m, 9) / 7)
    add(out.GetCellData(), "flag", (np.arange(m) % 2).astype(np.uint8))
    return out


def add(data: vtk.vtkDataSetAttributes, name: str, values: np.ndarray) -> None:
    arr = ns.numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    arr.SetName(name)
    data.AddArray(arr)


def expected(path: Path) -> dict:
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    g = reader.GetOutput()
    cells = []
    for c in range(g.GetNumberOfCells()):
        ids = g.GetCell(c).GetPointIds()
        cells.append([g.GetCellType(c), [ids.GetId(k) for k in range(ids.GetNumberOfIds())]])

    def arrays(data):
        return {
            data.GetArrayName(i): ns.vtk_to_numpy(data.GetArray(i)).tolist() for i in range(data.GetNumberOfArrays())
        }

    return {
        "points": ns.vtk_to_numpy(g.GetPoints().GetData()).tolist(),
        "cells": cells,
        "point_data": arrays(g.GetPointData()),
        "cell_data": arrays(g.GetCellData()),
        "dtypes": {
            g.GetPointData().GetArrayName(i): g.GetPointData().GetArray(i).GetDataTypeAsString()
            for i in range(g.GetPointData().GetNumberOfArrays())
        }
        | {
            g.GetCellData().GetArrayName(i): g.GetCellData().GetArray(i).GetDataTypeAsString()
            for i in range(g.GetCellData().GetNumberOfArrays())
        },
    }


# name: (data mode, encode appended, compressor, header type, byte order, pieces, connectivity bits)
VARIANTS = {
    "ascii": ("ascii", False, "none", 64, "little", 1, 64),
    "binary": ("binary", False, "none", 32, "little", 1, 64),
    "binary_zlib": ("binary", False, "zlib", 64, "little", 1, 64),
    "binary_lzma": ("binary", False, "lzma", 32, "little", 1, 64),
    "appended_raw": ("appended", False, "none", 64, "little", 1, 64),
    "appended_raw_zlib": ("appended", False, "zlib", 32, "little", 1, 64),
    "appended_raw_lzma": ("appended", False, "lzma", 64, "little", 1, 64),
    "appended_base64": ("appended", True, "none", 32, "little", 1, 64),
    "appended_base64_zlib": ("appended", True, "zlib", 64, "little", 1, 64),
    "bigendian": ("appended", False, "zlib", 64, "big", 1, 64),
    "pieces": ("appended", False, "zlib", 64, "little", 2, 64),
    "int32_ids": ("binary", False, "none", 32, "little", 1, 32),
    "lz4": ("appended", False, "lz4", 64, "little", 1, 64),
}


def with_32bit_cells(grid: vtk.vtkUnstructuredGrid) -> vtk.vtkUnstructuredGrid:
    """A copy whose connectivity and offsets are stored (so written) as Int32."""
    out = vtk.vtkUnstructuredGrid()
    out.DeepCopy(grid)
    cells = out.GetCells()
    cells.ConvertTo32BitStorage()
    out.SetCells(out.GetCellTypesArray(), cells)
    return out


def write(grid, name: str, mode, encode, compressor, header, order, pieces, id_type) -> Path:
    if id_type == 32:
        grid = with_32bit_cells(grid)
    w = vtk.vtkXMLUnstructuredGridWriter()
    path = HERE / f"mixed_{name}.vtu"
    w.SetFileName(str(path))
    w.SetInputData(grid)
    {"ascii": w.SetDataModeToAscii, "binary": w.SetDataModeToBinary, "appended": w.SetDataModeToAppended}[mode]()
    w.SetEncodeAppendedData(encode)
    {
        "none": w.SetCompressorTypeToNone,
        "zlib": w.SetCompressorTypeToZLib,
        "lzma": w.SetCompressorTypeToLZMA,
        "lz4": w.SetCompressorTypeToLZ4,
    }[compressor]()
    w.SetBlockSize(256)  # several compression blocks per array
    w.SetHeaderType(vtk.vtkXMLWriter.UInt64 if header == 64 else vtk.vtkXMLWriter.UInt32)
    w.SetByteOrder(vtk.vtkXMLWriter.BigEndian if order == "big" else vtk.vtkXMLWriter.LittleEndian)
    w.SetNumberOfPieces(pieces)
    assert w.Write() == 1, name
    return path


if __name__ == "__main__":
    grid = build()
    table: dict = {}
    for name, options in VARIANTS.items():
        path = write(grid, name, *options)
        if name == "lz4":
            continue  # meshferry refuses it; VTK reads it
        exp = expected(path)
        if name == "ascii":
            table["mixed"] = exp
        elif exp != table["mixed"]:
            table[name] = exp
    (HERE / "expected.json").write_text(json.dumps(table))
    print("separate expectations:", [k for k in table if k != "mixed"])
    for p in sorted(HERE.glob("*.vtu")):
        print(f"{p.name}: {p.stat().st_size} bytes")
    print("VTK", vtk.vtkVersion.GetVTKVersion())
