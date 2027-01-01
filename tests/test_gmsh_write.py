"""Gmsh MSH 4.1 writer: round trips through the reader, and meshes not read from Gmsh.

tools/check_gmsh_writer.py opens the same files in gmsh itself (run by hand; needs gmsh).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from compare import assert_same

import meshferry as mf
from meshferry import gmsh

DATA = Path(__file__).parent / "data" / "gmsh"
FIXTURES = sorted(p.stem for p in DATA.glob("*.msh"))


@pytest.mark.parametrize("binary", [False, True], ids=["ascii", "binary"])
@pytest.mark.parametrize("name", FIXTURES)
def test_gmsh_files_round_trip(tmp_path, name, binary):
    mesh = gmsh.read(DATA / f"{name}.msh")
    gmsh.write(tmp_path / "out.msh", mesh, binary=binary)
    assert_same(mesh, gmsh.read(tmp_path / "out.msh"))


def test_named_and_unnamed_groups_are_written_as_such(tmp_path):
    mesh = gmsh.read(DATA / "boxes_tet10_ascii.msh")
    gmsh.write(tmp_path / "out.msh", mesh)
    text = (tmp_path / "out.msh").read_text()
    names = text[text.index("$PhysicalNames") : text.index("$EndPhysicalNames")]
    assert '"lower"' in names and '"origin"' in names
    assert "physical_" not in names  # unnamed group stays unnamed, with its tag


def scratch_mesh() -> mf.Mesh:
    """A 2D mesh built by hand: no ids, no entities, sets that split blocks and a point set
    with no vertex cells."""
    x, y = np.meshgrid(np.arange(4.0), np.arange(3.0))
    points = np.column_stack([x.ravel(), y.ravel()])  # 12 points, 4 x 3 grid
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [4, 5, 9, 8], [6, 7, 11, 10]])
    tris = np.array([[2, 3, 7], [2, 7, 6], [5, 6, 10], [5, 10, 9]])
    lines = np.array([[0, 1], [1, 2], [2, 3]])
    return mf.Mesh(
        points=points,
        blocks=[mf.CellBlock("quad4", quads), mf.CellBlock("tri3", tris), mf.CellBlock("line2", lines)],
        point_sets={"left": np.array([0, 4, 8]), "corner": np.array([11])},
        cell_sets={
            "a": {0: np.array([0, 3]), 1: np.array([1])},  # interleaved with b in both blocks
            "b": {0: np.array([1, 2]), 1: np.array([0, 2, 3])},
            "ab": {0: np.array([0, 1, 2, 3])},
            "bottom": {2: np.array([0, 1, 2])},
        },
    )


@pytest.mark.parametrize("binary", [False, True], ids=["ascii", "binary"])
def test_mesh_not_from_gmsh(tmp_path, binary):
    mesh = scratch_mesh()
    gmsh.write(tmp_path / "out.msh", mesh, binary=binary)
    back = gmsh.read(tmp_path / "out.msh")

    np.testing.assert_array_equal(back.points[:, :2], mesh.points)
    np.testing.assert_array_equal(back.points[:, 2], 0)
    np.testing.assert_array_equal(back.point_data["id"], np.arange(1, 13))
    # The point sets came back as vertex cells, after the original blocks.
    assert [b.type for b in back.blocks] == ["quad4", "tri3", "line2", "vertex"]
    for a, b in zip(mesh.blocks, back.blocks, strict=False):
        np.testing.assert_array_equal(a.cells, b.cells)
    np.testing.assert_array_equal(np.concatenate([b.cell_data["id"] for b in back.blocks]), np.arange(1, 16))
    for name, members in mesh.cell_sets.items():
        assert {b: ids.tolist() for b, ids in back.cell_sets[name].items()} == {
            b: ids.tolist() for b, ids in members.items()
        }
    for name, ids in mesh.point_sets.items():
        np.testing.assert_array_equal(back.point_sets[name], ids)
        assert back.blocks[3].cells[back.cell_sets[name][3]].ravel().tolist() == ids.tolist()
    # One entity per combination of sets within a dimension: quads {a, ab}, {b, ab}, {b, ab},
    # {a, ab}; triangles {b}, {a}, {b}, {b}.
    q, t = (back.blocks[i].cell_data["gmsh:entity"].tolist() for i in (0, 1))
    assert q[0] == q[3] != q[1] == q[2]
    assert t[0] == t[2] == t[3] != t[1]
    assert len({*q, *t}) == 4


def test_writing_a_mesh_read_back_is_stable(tmp_path):
    """Second generation files are byte-identical: nothing drifts between round trips."""
    gmsh.write(tmp_path / "1.msh", scratch_mesh())
    gmsh.write(tmp_path / "2.msh", gmsh.read(tmp_path / "1.msh"))
    gmsh.write(tmp_path / "3.msh", gmsh.read(tmp_path / "2.msh"))
    assert (tmp_path / "2.msh").read_bytes() == (tmp_path / "3.msh").read_bytes()


def test_point_set_already_vertex_cells_gets_no_new_vertices(tmp_path):
    mesh = gmsh.read(DATA / "boxes_tet10_ascii.msh")
    assert "origin" in mesh.point_sets
    gmsh.write(tmp_path / "out.msh", mesh)
    back = gmsh.read(tmp_path / "out.msh")
    assert [len(b) for b in back.blocks] == [len(b) for b in mesh.blocks]


def test_unused_points_are_written(tmp_path):
    mesh = mf.Mesh(
        points=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]]),
        blocks=[mf.CellBlock("tri3", np.array([[0, 1, 2]]))],
    )
    gmsh.write(tmp_path / "out.msh", mesh)
    back = gmsh.read(tmp_path / "out.msh")
    np.testing.assert_array_equal(back.points, mesh.points)


def test_points_only(tmp_path):
    mesh = mf.Mesh(points=np.eye(3))
    gmsh.write(tmp_path / "out.msh", mesh, binary=True)
    back = gmsh.read(tmp_path / "out.msh")
    np.testing.assert_array_equal(back.points, mesh.points)
    assert back.blocks == []


def test_ids_kept_or_renumbered(tmp_path):
    mesh = mf.Mesh(
        points=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        blocks=[mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"id": np.array([40])})],
        point_data={"id": np.array([7, 3, 9])},
    )
    gmsh.write(tmp_path / "kept.msh", mesh)
    kept = gmsh.read(tmp_path / "kept.msh")
    assert kept.point_data["id"].tolist() == [7, 3, 9]
    assert kept.blocks[0].cell_data["id"].tolist() == [40]
    gmsh.write(tmp_path / "new.msh", mesh, keep_ids=False)
    new = gmsh.read(tmp_path / "new.msh")
    assert new.point_data["id"].tolist() == [1, 2, 3]
    assert new.blocks[0].cell_data["id"].tolist() == [1]


def test_blocks_without_ids_numbered_after_those_with(tmp_path):
    mesh = mf.Mesh(
        points=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        blocks=[
            mf.CellBlock("line2", np.array([[0, 1], [1, 2]])),
            mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"id": np.array([5])}),
        ],
    )
    gmsh.write(tmp_path / "out.msh", mesh)
    back = gmsh.read(tmp_path / "out.msh")
    assert back.blocks[0].cell_data["id"].tolist() == [6, 7]
    assert back.blocks[1].cell_data["id"].tolist() == [5]


def _tri_mesh(**change) -> mf.Mesh:
    return mf.Mesh(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))], **change
    )


def test_repeated_point_ids_are_renumbered_with_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="point data 'id' repeats"):
        gmsh.write(tmp_path / "out.msh", _tri_mesh(point_data={"id": np.array([4, 4, 2])}))
    assert gmsh.read(tmp_path / "out.msh").point_data["id"].tolist() == [1, 2, 3]


def test_points_without_ids_numbered_after_the_largest(tmp_path):
    gmsh.write(tmp_path / "out.msh", _tri_mesh(point_data={"id": np.array([0, 7, -1])}))
    assert gmsh.read(tmp_path / "out.msh").point_data["id"].tolist() == [8, 7, 9]


def test_non_integer_point_ids_are_not_used(tmp_path):
    gmsh.write(tmp_path / "out.msh", _tri_mesh(point_data={"id": np.array([1.5, 2, 3])}))
    assert gmsh.read(tmp_path / "out.msh").point_data["id"].tolist() == [1, 2, 3]


def test_quotes_in_set_names(tmp_path):
    with pytest.raises(ValueError, match="cannot contain quotes"):
        gmsh.write(tmp_path / "out.msh", _tri_mesh(cell_sets={'say "hi"': {0: np.array([0])}}))


def test_repeated_element_ids_across_blocks(tmp_path):
    mesh = mf.Mesh(
        points=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        blocks=[
            mf.CellBlock("line2", np.array([[0, 1]]), {"id": np.array([5])}),
            mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"id": np.array([5])}),
        ],
    )
    with pytest.warns(UserWarning, match="cell data 'id' repeats"):
        gmsh.write(tmp_path / "out.msh", mesh)
    back = gmsh.read(tmp_path / "out.msh")
    assert [b.cell_data["id"].tolist() for b in back.blocks] == [[1], [2]]
