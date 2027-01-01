"""STL, PLY, OBJ and VTP: surface formats.

Fixtures (tests/data/surface/make_fixtures.py): files VTK's own writers wrote, checked
against what VTK's readers make of them (<file>.json), and gmsh's multi-solid ASCII STL.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from compare import assert_same

import meshferry as mf
from meshferry import obj, ply, stl, vtp

DATA = Path(__file__).parent / "data" / "surface"
VTK_TYPES = {1: "vertex", 3: "line2", 5: "tri3", 9: "quad4"}


def expected(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


def corners(mesh: mf.Mesh) -> list[list[list[float]]]:
    """Each cell's corner coordinates, block by block (independent of point numbering)."""
    return [mesh.points[c].tolist() for b in mesh.blocks for c in b.cells]


def vtk_corners(exp: dict) -> list[list[list[float]]]:
    pts = np.array(exp["points"])
    by_type: dict[str, list] = {}
    for t, ids in exp["cells"]:
        by_type.setdefault(VTK_TYPES[t], []).append(pts[ids].tolist())
    return [c for name in ("vertex", "line2", "tri3", "quad4") for c in by_type.get(name, [])]


# --- VTP ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sphere_plane_ascii.vtp", "sphere_plane_appended.vtp", "sections.vtp"])
def test_vtp_against_vtk(name):
    mesh = vtp.read(DATA / name)
    exp = expected(name)
    np.testing.assert_array_equal(mesh.points, exp["points"])
    types = [VTK_TYPES[t] for t, _ in exp["cells"]]
    for b in mesh.blocks:
        rows = [i for i, t in enumerate(types) if t == b.type]
        assert b.cells.tolist() == [exp["cells"][i][1] for i in rows], b.type
        for key, arr in exp["cell_data"].items():
            np.testing.assert_array_equal(b.cell_data[key], np.array(arr["values"])[rows], err_msg=key)
    assert sum(len(b) for b in mesh.blocks) == len(types)
    for key, arr in exp["point_data"].items():
        np.testing.assert_array_equal(mesh.point_data[key], arr["values"], err_msg=key)
        assert mesh.point_data[key].dtype == np.dtype(arr["dtype"])


def test_vtp_sections_split_like_vtk():
    mesh = vtp.read(DATA / "sections.vtp")
    assert [(b.type, len(b)) for b in mesh.blocks] == [("vertex", 3), ("line2", 4), ("tri3", 6), ("quad4", 1)]


@pytest.mark.parametrize("encoding", ["ascii", "binary", "appended"])
def test_vtp_round_trip(tmp_path, encoding):
    mesh = vtp.read(DATA / "sphere_plane_ascii.vtp")
    mesh = mf.Mesh(
        mesh.points,
        mesh.blocks,
        mesh.point_data,
        point_sets={"low": np.flatnonzero(mesh.points[:, 2] < 0)},
        cell_sets={"some": {0: np.array([0, 5]), 1: np.array([2])}},
    )
    vtp.write(tmp_path / "m.vtp", mesh, encoding=encoding)
    assert_same(vtp.read(tmp_path / "m.vtp"), mesh)


def test_vtp_orders_blocks_by_section(tmp_path):
    pts = np.eye(4, 3)
    mesh = mf.Mesh(
        pts,
        [
            mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"k": np.array([1])}),
            mf.CellBlock("vertex", np.array([[3]]), {"k": np.array([2])}),
            mf.CellBlock("line2", np.array([[0, 3]]), {"k": np.array([3])}),
        ],
        cell_sets={"s": {0: np.array([0]), 1: np.array([0])}},
    )
    vtp.write(tmp_path / "m.vtp", mesh)
    back = vtp.read(tmp_path / "m.vtp")
    assert [(b.type, b.cell_data["k"].tolist()) for b in back.blocks] == [
        ("vertex", [2]),
        ("line2", [3]),
        ("tri3", [1]),
    ]
    assert {b: v.tolist() for b, v in back.cell_sets["s"].items()} == {0: [0], 2: [0]}


def test_vtp_refuses_volume_cells(tmp_path):
    mesh = mf.Mesh(np.eye(4, 3), [mf.CellBlock("tet4", np.array([[0, 1, 2, 3]]))])
    with pytest.raises(ValueError, match="not tet4"):
        vtp.write(tmp_path / "m.vtp", mesh)


# --- PLY ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sphere_plane_ascii.ply", "sphere_plane_binary.ply"])
def test_ply_against_vtk(name):
    mesh = ply.read(DATA / name)
    exp = expected(name)
    np.testing.assert_array_equal(mesh.points, exp["points"])
    assert corners(mesh) == vtk_corners(exp)
    normals = np.column_stack([mesh.point_data[k] for k in ("nx", "ny", "nz")])
    np.testing.assert_array_equal(normals, exp["point_data"]["Normals"]["values"])


def test_ply_ascii_and_binary_agree():
    assert_same(ply.read(DATA / "sphere_plane_ascii.ply"), ply.read(DATA / "sphere_plane_binary.ply"))


@pytest.mark.parametrize("binary", [True, False])
def test_ply_round_trip(tmp_path, binary):
    rng = np.random.default_rng(1)
    pts = rng.random((6, 3))
    mesh = mf.Mesh(
        pts,
        [
            mf.CellBlock(
                "tri3", np.array([[0, 1, 2], [1, 3, 2]]), {"a": np.array([1.0, 2.0]), "v": rng.random((2, 3))}
            ),
            mf.CellBlock("quad4", np.array([[0, 1, 4, 5]]), {"a": np.array([4.0]), "v": rng.random((1, 3))}),
        ],
        point_data={"t": np.arange(6.0), "n": rng.random((6, 3)), "i": np.arange(6, dtype=np.int32)},
    )
    ply.write(tmp_path / "m.ply", mesh, binary=binary)
    assert_same(ply.read(tmp_path / "m.ply"), mesh)


def test_ply_big_endian_and_mixed_faces(tmp_path):
    """Binary big-endian, triangles and quads interleaved (list lengths differ)."""
    head = (
        b"ply\nformat binary_big_endian 1.0\nelement vertex 5\nproperty double x\nproperty double y\n"
        b"property double z\nelement face 3\nproperty list uchar int vertex_indices\nproperty short tag\n"
        b"element edge 1\nproperty int vertex1\nproperty int vertex2\nend_header\n"
    )
    pts = np.arange(15, dtype=">f8").reshape(5, 3)
    faces = b"".join(
        np.array([len(f)], ">u1").tobytes() + np.array(f, ">i4").tobytes() + np.array([t], ">i2").tobytes()
        for f, t in (([0, 1, 2], 7), ([1, 2, 3, 4], 8), ([2, 3, 4], 9))
    )
    (tmp_path / "m.ply").write_bytes(head + pts.tobytes() + faces + np.array([0, 1], ">i4").tobytes())
    with pytest.warns(UserWarning, match="skipping element 'edge'"):
        mesh = ply.read(tmp_path / "m.ply")
    np.testing.assert_array_equal(mesh.points, pts)
    assert [(b.type, b.cells.tolist(), b.cell_data["tag"].tolist()) for b in mesh.blocks] == [
        ("tri3", [[0, 1, 2], [2, 3, 4]], [7, 9]),
        ("quad4", [[1, 2, 3, 4]], [8]),
    ]


def test_ply_refuses(tmp_path):
    (tmp_path / "p.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n" + "0 0 0\n" * 5 + "5 0 1 2 3 4\n"
    )
    with pytest.raises(ValueError, match="faces of 5 vertices"):
        ply.read(tmp_path / "p.ply")
    with pytest.raises(ValueError, match="not tri6"):
        ply.write(tmp_path / "m.ply", mf.Mesh(np.eye(6, 3), [mf.CellBlock("tri6", np.arange(6)[None])]))
    with pytest.warns(UserWarning, match="no sets"):
        ply.write(
            tmp_path / "m.ply",
            mf.Mesh(np.eye(3), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))], point_sets={"a": np.array([0])}),
        )


# --- OBJ ---------------------------------------------------------------------------


def test_obj_against_vtk():
    mesh = obj.read(DATA / "sphere_plane.obj")
    assert corners(mesh) == vtk_corners(expected("sphere_plane.obj"))


def test_obj_syntax(tmp_path):
    (tmp_path / "m.obj").write_text(
        "# comment\nmtllib x.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0 1.0\nv 0 1 0\nvn 0 0 1\nvt 0 0\n"
        "o part\ng top side\nusemtl red\nf 1/1/1 2/1/1 3/1/1\nf -4//1 -3//1 -2//1 -1//1\n"
        "g\nl 1 2 3\np 4 1\ns off\n"
    )
    mesh = obj.read(tmp_path / "m.obj")
    assert [(b.type, b.cells.tolist()) for b in mesh.blocks] == [
        ("vertex", [[3], [0]]),
        ("line2", [[0, 1], [1, 2]]),
        ("tri3", [[0, 1, 2]]),
        ("quad4", [[0, 1, 2, 3]]),
    ]
    sets = {k: {b: v.tolist() for b, v in s.items()} for k, s in mesh.cell_sets.items()}
    assert sets == {"part": {0: [0, 1], 1: [0, 1], 2: [0], 3: [0]}, "top": {2: [0], 3: [0]}, "side": {2: [0], 3: [0]}}


def test_obj_round_trip(tmp_path):
    pts = np.random.default_rng(2).random((6, 3))
    mesh = mf.Mesh(
        pts,
        [
            mf.CellBlock("vertex", np.array([[5]])),
            mf.CellBlock("line2", np.array([[0, 5]])),
            mf.CellBlock("tri3", np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]])),
            mf.CellBlock("quad4", np.array([[0, 1, 4, 5]])),
        ],
        cell_sets={"g1": {2: np.array([0, 2])}, "g2": {2: np.array([2]), 1: np.array([0])}},
    )
    obj.write(tmp_path / "m.obj", mesh)
    assert_same(obj.read(tmp_path / "m.obj"), mesh)


def test_obj_refuses(tmp_path):
    (tmp_path / "p.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 2 0\nf 1 2 3 4 5\n")
    with pytest.raises(ValueError, match="faces of 5 vertices"):
        obj.read(tmp_path / "p.obj")
    tri = mf.CellBlock("tri3", np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="whitespace"):
        obj.write(tmp_path / "m.obj", mf.Mesh(np.eye(3), [tri], cell_sets={"a b": {0: np.array([0])}}))
    with pytest.warns(UserWarning, match="point data"):
        obj.write(tmp_path / "m.obj", mf.Mesh(np.eye(3), [tri], point_data={"t": np.zeros(3)}))


# --- STL ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sphere_plane_ascii.stl", "sphere_plane_binary.stl"])
def test_stl_against_vtk(name):
    mesh = stl.read(DATA / name)
    exp = expected(name)
    assert corners(mesh) == vtk_corners(exp)
    assert len(mesh.points) == len(exp["points"])  # both merge repeated vertices


def test_stl_gmsh_solids_become_sets():
    mesh = stl.read(DATA / "gmsh_solids.stl")
    exp = expected("gmsh_solids.stl")
    assert sorted(mesh.cell_sets) == sorted(exp)
    for name, tris in exp.items():
        got = mesh.points[mesh.blocks[0].cells[mesh.cell_sets[name][0]]]
        np.testing.assert_allclose(got, tris, rtol=0, atol=1e-12)


def test_stl_round_trip(tmp_path):
    mesh = stl.read(DATA / "gmsh_solids.stl")
    stl.write(tmp_path / "a.stl", mesh, binary=False)
    assert_same(stl.read(tmp_path / "a.stl"), mesh)
    stl.write(tmp_path / "b.stl", mesh)
    back = stl.read(tmp_path / "b.stl")
    assert back.blocks[0].cells.tolist() == mesh.blocks[0].cells.tolist()
    np.testing.assert_allclose(back.points, mesh.points, rtol=1e-7, atol=1e-7)  # float32
    assert not back.cell_sets  # binary STL has no solids


def test_stl_refuses_other_cells(tmp_path):
    mesh = mf.Mesh(np.eye(4, 3), [mf.CellBlock("quad4", np.array([[0, 1, 2, 3]]))])
    with pytest.raises(ValueError, match="only tri3"):
        stl.write(tmp_path / "m.stl", mesh)
    (tmp_path / "x.stl").write_bytes(b"\0" * 90)
    with pytest.raises(ValueError, match="not an STL file"):
        stl.read(tmp_path / "x.stl")


def test_stl_overlapping_sets_give_one_solid(tmp_path):
    tri = mf.CellBlock("tri3", np.array([[0, 1, 2], [0, 2, 3]]))
    mesh = mf.Mesh(np.eye(4, 3), [tri], cell_sets={"a": {0: np.array([0, 1])}, "b": {0: np.array([1])}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stl.write(tmp_path / "m.stl", mesh, binary=False, name="whole")
    assert (tmp_path / "m.stl").read_text().count("solid whole") == 2  # solid ... endsolid


def test_stl_and_obj_with_windows_line_endings(tmp_path):
    for name, module in (("gmsh_solids.stl", stl), ("sphere_plane.obj", obj)):
        text = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(text.replace(b"\n", b"\r\n"))
        assert_same(module.read(tmp_path / name), module.read(DATA / name))
