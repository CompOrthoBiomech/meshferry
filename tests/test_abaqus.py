"""Abaqus .inp reader and writer.

- Files gmsh's Abaqus writer wrote (tests/data/abaqus/make_fixtures.py), against gmsh's API.
- cae_style.inp: written by hand in Abaqus/CAE's layout (parts, instances, surfaces).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from compare import assert_same
from geometry import check_node_positions

import meshferry as mf
from meshferry import abaqus, gmsh
from meshferry.cells import BY_GMSH
from meshferry.node_order import reorder

DATA = Path(__file__).parent / "data" / "abaqus"
GMSH_WRITTEN = sorted(p.stem for p in DATA.glob("*.json"))


@pytest.fixture(scope="module", params=GMSH_WRITTEN)
def case(request):
    name = request.param
    return name, abaqus.read(DATA / f"{name}.inp"), json.loads((DATA / f"{name}.json").read_text())


def test_nodes_and_labels(case):
    _, mesh, exp = case
    got = dict(zip(mesh.point_data["id"].tolist(), mesh.points.tolist(), strict=True))
    want = dict(zip(exp["node_tags"], exp["coords"], strict=True))
    assert got.keys() == want.keys()
    np.testing.assert_allclose([got[k] for k in want], list(want.values()), rtol=0, atol=1e-12)


def test_elements_match_gmsh_in_gmsh_node_order(case):
    """meshferry's Abaqus -> FEBio order, then FEBio -> Gmsh order, gives back exactly the
    nodes gmsh's API lists for each element."""
    _, mesh, exp = case
    ids = mesh.point_data["id"]
    for gmsh_type, e in exp["elements"].items():
        ct = BY_GMSH[int(gmsh_type)]
        if ct.dimension == 0:
            continue  # points are only node sets in .inp
        got = {}
        for b in mesh.blocks:
            if b.type == ct.name:
                rows = ids[reorder(b.cells, b.type, "febio", "gmsh")].tolist()
                got |= dict(zip(b.cell_data["id"].tolist(), rows, strict=True))
        want = dict(zip(e["tags"], e["nodes"], strict=True))
        if ct.dimension == 3:  # gmsh writes only grouped lower-dimension elements
            assert got.keys() == want.keys(), ct.name
        if not got:
            continue  # lower-dimension elements in no group are not in the file
        assert got == {k: want[k] for k in got}, ct.name


def test_nodes_sit_where_febio_numbering_puts_them(case):
    _, mesh, _ = case
    assert check_node_positions(mesh)


def test_named_groups_are_sets(case):
    _, mesh, exp = case
    ids = mesh.point_data["id"]
    for g in exp["physical"]:
        if not g["name"]:
            continue
        assert ids[mesh.point_sets[g["name"]]].tolist() == sorted(g["nodes"]), g["name"]
        if g["dim"] > 0:
            got = {
                int(mesh.blocks[b].cell_data["id"][r]) for b, rows in mesh.cell_sets[g["name"]].items() for r in rows
            }
            assert got == set(g["elements"]), g["name"]


def test_round_trip_without_surfaces(tmp_path, case):
    _, mesh, _ = case
    abaqus.write(tmp_path / "out.inp", mesh, surfaces=False)
    assert_same(mesh, abaqus.read(tmp_path / "out.inp"))


def _faces(mesh: mf.Mesh, name: str, oriented: bool = True) -> set[tuple[int, ...]]:
    """A cell set's face cells, as node-label tuples: corners rotated to start at the
    smallest label (orientation kept), or sorted."""
    out = set()
    ids = mesh.point_data["id"]
    for b, rows in mesh.cell_sets[name].items():
        if mesh.blocks[b].dimension != 2:
            continue
        for row in ids[mesh.blocks[b].cells[rows]].tolist():
            k = row.index(min(row[:4] if len(row) in (4, 8, 9) else row[:3]))
            n = 4 if len(row) in (4, 8, 9) else 3
            out.add(tuple(row[k:n] + row[:k]) if oriented else tuple(sorted(row[:n])))
    return out


@pytest.mark.parametrize("name", ["box_hex8", "box_hex20", "box_hex27", "slab_penta6", "slab_penta15"])
def test_face_sets_become_surfaces_and_come_back(tmp_path, name):
    """Decision 1: boundary faces in sets are written as *SURFACE (no shell elements) and
    read back as the same faces, outward (gmsh orients the slab's base inward; an Abaqus
    face is always outward, so only the face is kept there, not its orientation)."""
    mesh = abaqus.read(DATA / f"{name}.inp")
    abaqus.write(tmp_path / "out.inp", mesh)
    text = (tmp_path / "out.inp").read_text()
    assert "*Surface, type=ELEMENT" in text
    assert "type=S4" not in text and "type=S3" not in text and "type=S8R" not in text
    back = abaqus.read(tmp_path / "out.inp")
    solids = [b for b in mesh.blocks if b.dimension == 3]
    assert [b.type for b in back.blocks if b.dimension == 3] == [b.type for b in solids]
    face_sets = [s for s, m in mesh.cell_sets.items() if all(mesh.blocks[b].dimension == 2 for b in m)]
    assert face_sets
    for s in face_sets:
        assert _faces(back, s, oriented=False) == _faces(mesh, s, oriented=False), s
        if name.startswith("box"):  # gmsh's box boundary faces are outward: orientation kept
            assert _faces(back, s) == _faces(mesh, s), s
    assert sum(len(b) for b in back.blocks if b.dimension == 2) == sum(len(b) for b in mesh.blocks if b.dimension == 2)


@pytest.mark.parametrize("name", ["box_hex20", "box_hex27", "slab_penta15", "boxes_tet10"])
def test_every_face_of_every_solid_is_outward(tmp_path, name):
    """A surface with faces S1..Sn of every solid: each face cell points out of its element
    (CalculiX's face tables through meshferry's node order)."""
    mesh = abaqus.read(DATA / f"{name}.inp")
    b = next(i for i, blk in enumerate(mesh.blocks) if blk.dimension == 3)
    solid = mesh.blocks[b]
    n_faces = {"hex": 6, "tet": 4, "pen": 5}[solid.type[:3]]
    text = (DATA / f"{name}.inp").read_text()
    text += "*Elset, elset=ALLSOLID\n" + ",\n".join(map(str, solid.cell_data["id"].tolist())) + "\n"
    checked = 0
    for k in range(1, n_faces + 1):  # one surface per face number: each face's element is known
        text += f"*Surface, name=F{k}\nALLSOLID, S{k}\n"
    (tmp_path / "all.inp").write_text(text)
    back = abaqus.read(tmp_path / "all.inp")
    centres = back.points[back.blocks[b].cells].mean(axis=1)
    for k in range(1, n_faces + 1):
        ((fb, rows),) = back.cell_sets[f"F{k}"].items()
        face = back.blocks[fb]
        x = back.points[face.cells[rows]]
        n = 3 if face.type.startswith("tri") else 4
        normal = np.cross(x[:, 1] - x[:, 0], x[:, n - 1] - x[:, 0])
        assert len(rows) == len(solid)
        assert np.all(np.einsum("ij,ij->i", normal, x[:, :n].mean(axis=1) - centres) > 0), f"S{k}"
        checked += 1
    assert checked == n_faces


# --- cae_style.inp ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def cae():
    return abaqus.read(DATA / "cae_style.inp")


def test_cae_instances_are_placed(cae):
    block = cae.points[:12]
    rotated = np.column_stack([-block[:, 1], block[:, 0], block[:, 2] + 3])
    np.testing.assert_allclose(cae.points[12:24], rotated, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cae.points[24:], [[0, 0, 5], [1, 0, 5], [1, 1, 5], [0, 1, 5]])
    assert cae.point_data["id"].tolist() == [*range(1, 13), *range(1, 13), 1, 2, 3, 4]


def test_cae_blocks_and_sets(cae):
    assert [(b.type, len(b)) for b in cae.blocks] == [("hex8", 4), ("quad4", 1), ("quad4", 6)]
    assert cae.blocks[0].cell_data["id"].tolist() == [1, 2, 1, 2]
    assert sorted(cae.point_sets) == ["Block-1.Set-Left", "Block-2.Set-Left", "Fixed", "Plate-1.Plate-Nodes", "Tip"]
    assert cae.point_sets["Fixed"].tolist() == [0, 3, 12, 15, 18, 21]
    assert cae.point_sets["Tip"].tolist() == [0, 3, 6, 9]
    sets = {k: {b: v.tolist() for b, v in m.items()} for k, m in cae.cell_sets.items()}
    assert sets == {
        "Block-1.Set-All": {0: [0, 1]},
        "Block-2.Set-All": {0: [2, 3]},
        "Block-1.Surf-Top": {2: [0, 1]},
        "Block-2.Surf-Top": {2: [2, 3]},
        "Plate-1.Plate-Bottom": {2: [4]},
        "Contact": {2: [5]},
    }  # internal sets (_Surf-Top_S2, _Contact_S1) are not returned


def test_cae_surface_faces_point_the_right_way(cae):
    faces = cae.blocks[2]
    x = cae.points[faces.cells]
    normal = np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 0])
    assert np.allclose(x[:2, :, 2], 1) and np.all(normal[:2, 2] > 0)  # Block-1 S2: top, up
    assert np.allclose(x[2:4, :, 2], 4) and np.all(normal[2:4, 2] > 0)  # Block-2 S2 after rotation
    assert np.allclose(x[4, :, 2], 5) and normal[4, 2] < 0  # Plate SNEG: down
    assert np.allclose(x[5, :, 2], 3) and normal[5, 2] < 0  # Contact: Block-2 element 1, S1, bottom


def test_cae_round_trip_keeps_geometry_and_sets(tmp_path, cae):
    """Written flat (ids repeat across instances, so renumbered, with a warning)."""
    with pytest.warns(UserWarning, match="repeats"):
        abaqus.write(tmp_path / "out.inp", cae)
    text = (tmp_path / "out.inp").read_text()
    assert "*Element, type=C3D8R" in text and "*Element, type=S4R" in text  # from the block labels
    back = abaqus.read(tmp_path / "out.inp")
    assert [b.label for b in back.blocks] == ["C3D8R", "S4R", None]
    np.testing.assert_array_equal(back.points, cae.points)
    assert [(b.type, len(b)) for b in back.blocks] == [("hex8", 4), ("quad4", 1), ("quad4", 6)]
    for b in range(3):
        np.testing.assert_array_equal(back.blocks[b].cells, cae.blocks[b].cells)
    assert back.point_sets.keys() == cae.point_sets.keys()
    for name in cae.cell_sets:
        assert {b: v.tolist() for b, v in back.cell_sets[name].items()} == {
            b: v.tolist() for b, v in cae.cell_sets[name].items()
        }, name


# --- element names -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("C3D4", "tet4"), ("C3D10", "tet10"), ("C3D10M", "tet10"), ("C3D10HS", "tet10"), ("C3D6", "penta6"),
        ("C3D15", "penta15"), ("C3D8", "hex8"), ("c3d8r", "hex8"), ("C3D8RH", "hex8"), ("C3D8I", "hex8"),
        ("C3D20R", "hex20"), ("C3D27", "hex27"), ("DC3D8", "hex8"), ("SC8R", "hex8"), ("SC6R", "penta6"),
        ("COH3D8", "hex8"), ("CPS3", "tri3"), ("CPE6", "tri6"), ("CAX4R", "quad4"), ("CPS8R", "quad8"),
        ("S3", "tri3"), ("S3R", "tri3"), ("STRI65", "tri6"), ("S4", "quad4"), ("S4R", "quad4"),
        ("S4R5", "quad4"), ("S8R", "quad8"), ("S8R5", "quad8"), ("S9R5", "quad9"), ("M3D4R", "quad4"),
        ("M3D9", "quad9"), ("R3D4", "quad4"), ("SFM3D4R", "quad4"), ("T3D2", "line2"), ("T3D3", "line3"),
        ("B31", "line2"), ("B32", "line3"), ("B33", "line2"), ("PIPE32", "line3"), ("SAX2", "line3"),
    ],
)  # fmt: skip
def test_element_names(name, expected):
    assert abaqus.element_type(name).name == expected


@pytest.mark.parametrize(("name", "message"), [("C3D5", "no Abaqus node order"), ("GK3D8", "not supported")])
def test_unsupported_element_names(name, message):
    with pytest.raises(ValueError, match=message):
        abaqus.element_type(name)


# --- errors and writer options -------------------------------------------------------------

BASE = """*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 0., 1., 0.
4, 0., 0., 1.
*Element, type=C3D4
1, 1, 2, 3, 4
"""


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("*Element, type=C3D4\n2, 1, 2, 3, 9\n", "node 9 is not defined"),
        ("*Element, type=C3D4\n2, 1, 2, 3\n", "needs 4 nodes per element"),
        ("*Element, type=XYZ1\n2, 1\n", "XYZ1 is not supported"),
        ("*Element, type=C3D27\n" + "2, " + ", ".join(["1"] * 20) + ", 0, 0, 0, 0, 0, 0, 0\n", "omitted nodes"),
        ("*Elset, elset=A\nB\n", "elset 'B' is not defined"),
        ("*Surface, name=S\n1, S5\n", "tet4 has faces S1..S4"),
        ("*Surface, name=S\n1, SPOS\n", "SPOS needs a shell"),
        ("*Surface, name=S\n1\n", "a face"),
        ("*Node, system=C\n5, 1., 2., 3.\n", "SYSTEM=C"),
        ("*Instance, name=I, part=Missing\n*End Instance\n", "part 'MISSING'"),
    ],
)
def test_bad_files(tmp_path, extra, message):
    (tmp_path / "m.inp").write_text(BASE + extra)
    with pytest.raises(ValueError, match=message):
        abaqus.read(tmp_path / "m.inp")


def test_include_loop(tmp_path):
    (tmp_path / "a.inp").write_text("*Include, input=b.inp\n")
    (tmp_path / "b.inp").write_text("*Include, input=a.inp\n")
    with pytest.raises(ValueError, match="INCLUDE loop"):
        abaqus.read(tmp_path / "a.inp")


def test_generate_without_step_and_sets_of_sets(tmp_path):
    (tmp_path / "m.inp").write_text(
        BASE + "*Nset, nset=A, generate\n1, 3\n*Nset, nset=B\nA, 4\n*Elset, elset=E\n1,\n*Elset, elset=F\nE\n"
    )
    mesh = abaqus.read(tmp_path / "m.inp")
    assert mesh.point_sets["A"].tolist() == [0, 1, 2]
    assert mesh.point_sets["B"].tolist() == [0, 1, 2, 3]
    assert mesh.cell_sets["F"][0].tolist() == [0]


def test_other_surface_types_are_skipped_with_a_warning(tmp_path):
    (tmp_path / "m.inp").write_text(BASE + "*Surface, type=SEGMENTS, name=R\nSTART, 0., 0.\n")
    with pytest.warns(UserWarning, match="TYPE=SEGMENTS skipped"):
        abaqus.read(tmp_path / "m.inp")


def test_interior_face_goes_to_the_element_it_points_out_of(tmp_path):
    """Two hexes share the face x = 1. A face oriented +x belongs to the left hex (S4),
    oriented -x to the right hex (S6)."""
    x, y, z = np.meshgrid([0.0, 1, 2], [0.0, 1], [0.0, 1], indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    def p(i, j, k):
        return i * 4 + j * 2 + k

    left = [p(0, 0, 0), p(1, 0, 0), p(1, 1, 0), p(0, 1, 0), p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)]
    right = [p(1, 0, 0), p(2, 0, 0), p(2, 1, 0), p(1, 1, 0), p(1, 0, 1), p(2, 0, 1), p(2, 1, 1), p(1, 1, 1)]
    plus_x = [p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)]
    mesh = mf.Mesh(
        points,
        [mf.CellBlock("hex8", np.array([left, right])), mf.CellBlock("quad4", np.array([plus_x, plus_x[::-1]]))],
        cell_sets={"plus": {1: np.array([0])}, "minus": {1: np.array([1])}},
    )
    abaqus.write(tmp_path / "out.inp", mesh)
    text = (tmp_path / "out.inp").read_text()
    assert "_plus_S4, S4" in text and "_minus_S6, S6" in text
    back = abaqus.read(tmp_path / "out.inp")
    for name, row in (("plus", 0), ("minus", 1)):
        ((b, rows),) = back.cell_sets[name].items()
        a, c = back.blocks[b].cells[rows[0]].tolist(), mesh.blocks[1].cells[row].tolist()
        k = a.index(c[0])
        assert a[k:] + a[:k] == c  # same face, same orientation


def test_face_cells_in_no_set_stay_elements_and_names_are_quoted(tmp_path):
    mesh = mf.Mesh(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        [mf.CellBlock("tet4", np.array([[0, 1, 2, 3]])), mf.CellBlock("tri3", np.array([[0, 2, 1]]))],
        point_sets={"my nodes": np.array([0, 1])},
    )
    abaqus.write(tmp_path / "out.inp", mesh, element_types={"tri3": "M3D3"})
    text = (tmp_path / "out.inp").read_text()
    assert "*Element, type=M3D3" in text and '*Nset, nset="my nodes"' in text
    back = abaqus.read(tmp_path / "out.inp")
    assert [b.type for b in back.blocks] == ["tet4", "tri3"]
    assert back.point_sets["my nodes"].tolist() == [0, 1]


@pytest.mark.parametrize(
    ("mesh", "kwargs", "message"),
    [
        (mf.Mesh(np.eye(3), [mf.CellBlock("vertex", np.array([[0]]))]), {}, "vertex cells are in no set"),
        (
            mf.Mesh(np.zeros((5, 3)), [mf.CellBlock("pyra5", np.array([[0, 1, 2, 3, 4]]))]),
            {},
            "pyra5 cells cannot be written",
        ),
        (mf.Mesh(np.eye(3)), {"element_types": {"tri3": "C3D4"}}, "C3D4 is a tet4, not tri3"),
        (
            mf.Mesh(np.eye(3), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))], cell_sets={'a"b': {0: np.array([0])}}),
            {},
            "cannot contain quotes",
        ),
    ],
)
def test_write_errors(tmp_path, mesh, kwargs, message):
    with pytest.raises(ValueError, match=message):
        abaqus.write(tmp_path / "out.inp", mesh, **kwargs)


def test_gmsh_mesh_to_abaqus_keeps_named_groups(tmp_path):
    mesh = gmsh.read(Path(__file__).parent / "data" / "gmsh" / "box_hex27_ascii.msh")
    abaqus.write(tmp_path / "out.inp", mesh)
    back = abaqus.read(tmp_path / "out.inp")
    assert sorted(back.cell_sets) == ["boundary", "solid"]
    assert [b.type for b in back.blocks] == ["hex27", "quad9"]
    check_node_positions(back)


def test_labels_keep_abaqus_names_and_element_types_override(tmp_path):
    text = BASE + "*Element, type=c3d4h\n2, 1, 2, 4, 3\n"
    (tmp_path / "m.inp").write_text(text)
    mesh = abaqus.read(tmp_path / "m.inp")
    assert [(b.type, b.label) for b in mesh.blocks] == [("tet4", "C3D4"), ("tet4", "C3D4H")]
    abaqus.write(tmp_path / "kept.inp", mesh)
    assert [b.label for b in abaqus.read(tmp_path / "kept.inp").blocks] == ["C3D4", "C3D4H"]
    abaqus.write(tmp_path / "forced.inp", mesh, element_types={"tet4": "C3D4T"})
    forced = abaqus.read(tmp_path / "forced.inp").blocks  # now one Abaqus type: one block
    assert [(b.label, len(b)) for b in forced] == [("C3D4T", 2)]


@pytest.mark.parametrize("label", ["HE8", "S4R", "", None])
def test_labels_that_are_not_abaqus_names_for_the_type_are_ignored(tmp_path, label):
    x, y, z = np.meshgrid([0.0, 1], [0.0, 1], [0.0, 1], indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    hexa = mf.CellBlock("hex8", np.array([[0, 4, 6, 2, 1, 5, 7, 3]]), label=label)
    abaqus.write(tmp_path / "out.inp", mf.Mesh(points, [hexa]))
    assert "*Element, type=C3D8\n" in (tmp_path / "out.inp").read_text()
