"""VTU reader and writer, against files VTK wrote (tests/data/vtu/make_fixtures.py) and
what VTK's own reader says is in them. tools/check_vtu_writer.py opens meshferry's files in
VTK (run by hand; needs vtk)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from compare import assert_same
from geometry import check_node_positions

import meshferry as mf
from meshferry import gmsh, vtu
from meshferry.cells import BY_VTK
from meshferry.node_order import reorder

DATA = Path(__file__).parent / "data" / "vtu"
FIXTURES = sorted(p.stem for p in DATA.glob("*.vtu") if p.stem != "mixed_lz4")
EXPECTED = json.loads((DATA / "expected.json").read_text())
DTYPES = {"double": "f8", "float": "f4", "long long": "i8", "int": "i4", "unsigned char": "u1"}


@pytest.fixture(scope="module", params=FIXTURES)
def case(request):
    name = request.param
    return name, vtu.read(DATA / f"{name}.vtu"), EXPECTED.get(name.removeprefix("mixed_"), EXPECTED["mixed"])


def test_read_matches_vtk(case):
    _, mesh, exp = case
    np.testing.assert_array_equal(mesh.points, exp["points"])
    types = [t for t, _ in exp["cells"]]
    assert [b.type for b in mesh.blocks] == [BY_VTK[t].name for t in dict.fromkeys(types)]
    for block in mesh.blocks:
        ids = [i for i, t in enumerate(types) if t == block.cell_type.vtk]
        vtk_order = reorder(block.cells, block.type, "febio", "vtk") if block.dimension else block.cells
        assert vtk_order.tolist() == [exp["cells"][i][1] for i in ids], block.type
        for name, values in exp["cell_data"].items():
            np.testing.assert_array_equal(block.cell_data[name], np.asarray(values)[ids], err_msg=name)
            assert block.cell_data[name].dtype == np.dtype(DTYPES[exp["dtypes"][name]]), name
    assert mesh.point_data.keys() == exp["point_data"].keys()
    for name, values in exp["point_data"].items():
        np.testing.assert_array_equal(mesh.point_data[name], values, err_msg=name)
        assert mesh.point_data[name].dtype == np.dtype(DTYPES[exp["dtypes"][name]]), name


def test_every_cell_type_in_febio_node_order(case):
    """The cells VTK built (vtkCellTypeSource) have every node where FEBio's numbering
    puts it, hex27 side-face centres included."""
    _, mesh, _ = case
    assert check_node_positions(mesh) == set(mf.CELL_TYPES) - {"vertex", "pyra5"}


def test_lz4_is_refused():
    with pytest.raises(ValueError, match="vtkLZ4DataCompressor is not supported"):
        vtu.read(DATA / "mixed_lz4.vtu")


def test_appended_arrays_are_decoded_to_their_own_length():
    """Appended base64: each array is several padded base64 streams; decoding any one
    through to the end of the appended data (meshio's bug) fails on Python >= 3.13.13."""
    text = (DATA / "mixed_appended_base64.vtu").read_text()
    appended = text[text.index("_", text.index("<AppendedData")) + 1 : text.rindex("</AppendedData>")].strip()
    assert re.search(r"=[A-Za-z0-9+/]", appended), "fixture should have padding inside the data"
    assert_same(vtu.read(DATA / "mixed_appended_base64.vtu"), vtu.read(DATA / "mixed_ascii.vtu"))


def test_truncated_appended_data(tmp_path):
    buf = (DATA / "mixed_appended_raw.vtu").read_bytes()
    end = buf.rindex(b"</AppendedData>")
    (tmp_path / "cut.vtu").write_bytes(buf[: end - 200] + buf[end:])
    with pytest.raises(ValueError, match="bytes short"):
        vtu.read(tmp_path / "cut.vtu")


MINIMAL = """<?xml version="1.0"?>
<VTKFile type="{kind}" version="1.0" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="4" NumberOfCells="1">
      <Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">
        0 0 0 1 0 0 0 1 0 0 0 1</DataArray></Points>
      <Cells>
        <DataArray type="Int64" Name="connectivity" format="ascii">{conn}</DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">{offsets}</DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">{type}</DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""


def _minimal(tmp_path, kind="UnstructuredGrid", conn="0 1 2 3", offsets="4", type="10") -> Path:
    path = tmp_path / "m.vtu"
    path.write_text(MINIMAL.format(kind=kind, conn=conn, offsets=offsets, type=type))
    return path


def test_minimal_ascii_file(tmp_path):
    mesh = vtu.read(_minimal(tmp_path))
    assert [b.type for b in mesh.blocks] == ["tet4"]
    assert mesh.blocks[0].cells.tolist() == [[0, 1, 2, 3]]
    assert vtu.read(_minimal(tmp_path, offsets="0 4")).blocks[0].cells.tolist() == [[0, 1, 2, 3]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "PolyData"}, "not a VTU file"),
        ({"type": "42"}, "VTK cell type 42 is not supported"),
        ({"type": "5"}, r"\(tri3\) cells must have 3 points"),
        ({"conn": "0 1 2"}, "offsets do not fit the connectivity"),
        ({"offsets": "4 8"}, "2 values for 1 cells"),
    ],
)
def test_bad_files(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        vtu.read(_minimal(tmp_path, **change))


# --- writer -----------------------------------------------------------------------------

ENCODINGS = [
    ("binary", "zlib"),
    ("binary", "lzma"),
    ("binary", None),
    ("appended", "zlib"),
    ("appended", None),
    ("ascii", None),
]


@pytest.mark.parametrize(("encoding", "compression"), ENCODINGS)
def test_vtk_file_round_trips(tmp_path, encoding, compression):
    mesh = vtu.read(DATA / "mixed_binary.vtu")
    vtu.write(tmp_path / "out.vtu", mesh, encoding=encoding, compression=compression)
    assert_same(mesh, vtu.read(tmp_path / "out.vtu"))


@pytest.mark.parametrize(("encoding", "compression"), ENCODINGS)
def test_gmsh_mesh_round_trips_with_its_sets(tmp_path, encoding, compression):
    mesh = gmsh.read(Path(__file__).parent / "data" / "gmsh" / "boxes_tet10_binary.msh")
    assert mesh.cell_sets and mesh.point_sets
    vtu.write(tmp_path / "out.vtu", mesh, encoding=encoding, compression=compression)
    assert_same(mesh, vtu.read(tmp_path / "out.vtu"))


def test_multi_block_compression_and_2d_points(tmp_path):
    """More than one 32 KiB compression block per array; 2D points come back with z = 0."""
    x, y = np.meshgrid(np.arange(60.0), np.arange(60.0))
    points = np.column_stack([x.ravel(), y.ravel()])
    i = np.arange(59)[:, None] + 60 * np.arange(59)[None, :]
    quads = np.stack([i, i + 1, i + 61, i + 60], axis=-1).reshape(-1, 4)
    mesh = mf.Mesh(points, [mf.CellBlock("quad4", quads)], point_data={"t": points[:, 0] * 0.5})
    vtu.write(tmp_path / "out.vtu", mesh, encoding="appended")
    back = vtu.read(tmp_path / "out.vtu")
    np.testing.assert_array_equal(back.points[:, :2], points)
    np.testing.assert_array_equal(back.points[:, 2], 0)
    np.testing.assert_array_equal(back.blocks[0].cells, quads)
    np.testing.assert_array_equal(back.point_data["t"], mesh.point_data["t"])


def test_tensor_and_bool_data(tmp_path):
    mesh = mf.Mesh(
        np.eye(3),
        [mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"F": np.eye(3)[None], "ok": np.array([True])})],
    )
    vtu.write(tmp_path / "out.vtu", mesh)
    block = vtu.read(tmp_path / "out.vtu").blocks[0]
    np.testing.assert_array_equal(block.cell_data["F"], np.eye(3).reshape(1, 9))  # (n, 3, 3) -> 9 components
    assert block.cell_data["ok"].tolist() == [1]


def _tri(**cell_data) -> mf.CellBlock:
    return mf.CellBlock("tri3", np.array([[0, 1, 2]]), cell_data)


@pytest.mark.parametrize(
    ("mesh", "kwargs", "message"),
    [
        (mf.Mesh(np.eye(3), [_tri(a=np.zeros((1, 2))), _tri(a=np.zeros((1, 3)))]), {}, "different components"),
        (mf.Mesh(np.eye(3), [_tri(a=np.array(["x"]))]), {}, "cannot be written to VTU"),
        (
            mf.Mesh(np.eye(3), [_tri()], point_data={"set:s": np.zeros(3, int)}, point_sets={"s": np.array([0])}),
            {},
            "already point data named 'set:s'",
        ),
        (mf.Mesh(np.eye(3), [_tri()]), {"encoding": "raw"}, "encoding 'raw'"),
        (mf.Mesh(np.eye(3), [_tri()]), {"compression": "lz4"}, "compression 'lz4'"),
    ],
)
def test_write_errors(tmp_path, mesh, kwargs, message):
    with pytest.raises(ValueError, match=message):
        vtu.write(tmp_path / "out.vtu", mesh, **kwargs)


def test_cell_data_on_some_blocks_is_filled(tmp_path):
    mesh = mf.Mesh(
        np.eye(3),
        [_tri(i=np.array([4]), f=np.array([0.5]), u=np.array([3], np.uint8)), _tri(), _tri(i=np.array([6]))],
    )
    vtu.write(tmp_path / "out.vtu", mesh)
    back = vtu.read(tmp_path / "out.vtu").blocks[0]
    assert back.cell_data["i"].tolist() == [4, -1, 6]
    np.testing.assert_array_equal(back.cell_data["f"], [0.5, np.nan, np.nan])
    assert back.cell_data["u"].tolist() == [3, 0, 0]
