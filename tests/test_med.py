"""MED reader and writer.

- Files MEDCoupling wrote (tests/data/med/make_fixtures.py), against what MEDCoupling
  reads back from them (<name>.json): coordinates, connectivity per type, numbers,
  groups on cells, faces and nodes, fields.
- gmsh_box.med: gmsh's MED export, against gmsh's own API.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from compare import assert_same
from geometry import check_node_positions

import meshferry as mf
from meshferry import med
from meshferry.cells import BY_GMSH
from meshferry.node_order import reorder

DATA = Path(__file__).parent / "data" / "med"
MEDCOUPLING = sorted(p.stem for p in DATA.glob("*.json") if p.stem != "gmsh_box")
NORM = {
    "NORM_SEG2": "line2",
    "NORM_SEG3": "line3",
    "NORM_TRI3": "tri3",
    "NORM_TRI6": "tri6",
    "NORM_QUAD4": "quad4",
    "NORM_QUAD8": "quad8",
    "NORM_QUAD9": "quad9",
    "NORM_TETRA4": "tet4",
    "NORM_TETRA10": "tet10",
    "NORM_PENTA6": "penta6",
    "NORM_PENTA15": "penta15",
    "NORM_HEXA8": "hex8",
    "NORM_HEXA20": "hex20",
    "NORM_HEXA27": "hex27",
}


@pytest.fixture(scope="module", params=MEDCOUPLING)
def case(request):
    name = request.param
    return name, med.read(DATA / f"{name}.med"), json.loads((DATA / f"{name}.json").read_text())


def test_points(case):
    _, mesh, exp = case
    np.testing.assert_allclose(mesh.points, exp["coords"], rtol=0, atol=1e-14)
    if exp["node_numbers"] is None:
        assert "id" not in mesh.point_data
    else:
        assert mesh.point_data["id"].tolist() == exp["node_numbers"]


def test_cells_are_medcouplings_in_febio_order(case):
    _, mesh, exp = case
    assert [b.type for b in mesh.blocks] == [NORM[t] for t in exp["cells"]]
    for b, (t, cells) in zip(mesh.blocks, exp["cells"].items(), strict=True):
        np.testing.assert_array_equal(b.cells, reorder(np.array(cells), NORM[t], "med"), err_msg=t)
    top = mesh.blocks[0]
    if exp["cell_numbers"] is None:
        assert "id" not in top.cell_data
    else:
        assert top.cell_data["id"].tolist() == exp["cell_numbers"]


def test_nodes_sit_where_febio_numbers_them(case):
    """Independent of the tables: every midside, face and centre node is where FEBio's
    shape functions put it, so the MED -> FEBio permutation is right."""
    name, mesh, _ = case
    assert name in check_node_positions(mesh)


def test_groups(case):
    """MEDCoupling's groups are per level (0: cells, -1: faces, 1: nodes), numbered within
    the level; meshferry's cell sets are per block."""
    _, mesh, exp = case
    blocks_by_dim: dict[int, list[int]] = {}
    for i, b in enumerate(mesh.blocks):
        blocks_by_dim.setdefault(b.dimension, []).append(i)
    top = mesh.blocks[0].dimension
    for group, levels in exp["groups"].items():
        for level, ids in levels.items():
            if level == "1":
                assert mesh.point_sets[group].tolist() == sorted(ids), group
                continue
            blocks = blocks_by_dim[top + int(level)]
            starts = np.cumsum([0] + [len(mesh.blocks[i]) for i in blocks])
            want = {}
            for j, i in enumerate(blocks):
                inside = [k - starts[j] for k in ids if starts[j] <= k < starts[j + 1]]
                if inside:
                    want[i] = inside
            got = {b: v.tolist() for b, v in mesh.cell_sets[group].items() if b in blocks}
            assert got == want, group
    n_groups = sum(1 for g in exp["groups"].values() if "1" in g)
    assert len(mesh.point_sets) == n_groups


def test_fields(case):
    _, mesh, exp = case
    for field, f in exp["fields"].items():
        values = np.array(f["values"]).reshape(-1, f["components"]).squeeze(axis=1 if f["components"] == 1 else None)
        got = mesh.point_data[field] if f["on"] == "nodes" else mesh.blocks[0].cell_data[field]
        np.testing.assert_allclose(got, values, rtol=0, atol=0)


def test_round_trip(case, tmp_path):
    _, mesh, _ = case
    med.write(tmp_path / "out.med", mesh)
    assert_same(med.read(tmp_path / "out.med"), mesh)


def test_gmsh_written():
    mesh = med.read(DATA / "gmsh_box.med")
    exp = json.loads((DATA / "gmsh_box.json").read_text())
    ids = mesh.point_data["id"]
    coords = dict(zip(exp["node_tags"], exp["coords"], strict=True))
    np.testing.assert_allclose(mesh.points, [coords[i] for i in ids.tolist()], rtol=0, atol=1e-12)
    for gmsh_type, e in exp["elements"].items():
        ct = BY_GMSH[int(gmsh_type)]
        want = dict(zip(e["tags"], e["nodes"], strict=True))
        got = {}
        for b in mesh.blocks:
            if b.type == ct.name:
                rows = ids[reorder(b.cells, b.type, "febio", "gmsh")].tolist()
                got |= dict(zip(b.cell_data["id"].tolist(), rows, strict=True))
        if ct.dimension == 3:
            assert got.keys() == want.keys()
        assert got == {k: want[k] for k in got}, ct.name  # gmsh writes only grouped elements
    for group, g in exp["groups"].items():
        members = mesh.cell_sets[group]
        got = sorted(int(t) for b, idx in members.items() for t in mesh.blocks[b].cell_data["id"][idx])
        if g["dim"] == 0:
            assert [ids[mesh.blocks[b].cells[idx, 0]].tolist() for b, idx in members.items()] == [g["ids"]]
        else:
            assert got == g["ids"], group
    assert check_node_positions(mesh) == {"tet10", "tri6"}


def _two_blocks() -> mf.Mesh:
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.0]])
    return mf.Mesh(
        pts,
        [
            mf.CellBlock("tet4", np.array([[0, 1, 2, 3]]), {"id": np.array([7]), "e": np.array([1.5])}),
            mf.CellBlock("tri3", np.array([[0, 1, 2]]), {"e": np.array([2.5])}),
            mf.CellBlock("tet4", np.array([[1, 2, 3, 4]]), {"id": np.array([3]), "e": np.array([0.5])}),
        ],
        point_data={"id": np.array([10, 20, 30, 40, 50]), "flag": np.array([True, False, True, False, True])},
        point_sets={"a": np.array([0, 4]), "b": np.array([4])},
        cell_sets={
            "both": {0: np.array([0]), 2: np.array([0])},
            "second": {2: np.array([0])},
            "face": {1: np.array([0])},
        },
    )


def test_blocks_of_one_type_are_stored_together(tmp_path):
    med.write(tmp_path / "m.med", _two_blocks())
    back = med.read(tmp_path / "m.med")
    assert [(b.type, len(b)) for b in back.blocks] == [("tet4", 2), ("tri3", 1)]
    assert back.blocks[0].cells.tolist() == [[0, 1, 2, 3], [1, 2, 3, 4]]
    assert back.blocks[0].cell_data["id"].tolist() == [7, 3]
    assert back.blocks[0].cell_data["e"].tolist() == [1.5, 0.5]
    assert back.blocks[1].cell_data["e"].tolist() == [2.5]
    assert "id" not in back.blocks[1].cell_data  # element numbers only for types that have them
    assert back.point_data["id"].tolist() == [10, 20, 30, 40, 50]
    assert back.point_data["flag"].tolist() == [1, 0, 1, 0, 1]
    assert {k: v.tolist() for k, v in back.point_sets.items()} == {"a": [0, 4], "b": [4]}
    assert {k: {b: i.tolist() for b, i in v.items()} for k, v in back.cell_sets.items()} == {
        "both": {0: [0, 1]},
        "second": {0: [1]},
        "face": {1: np.array([0])},
    }


def test_families_in_file(tmp_path):
    """One family per combination of groups: cells negative, nodes positive, 0 for none."""
    med.write(tmp_path / "m.med", _two_blocks(), name="part")
    with h5py.File(tmp_path / "m.med") as f:
        assert [int(f["INFOS_GENERALES"].attrs[k]) for k in ("MAJ", "MIN", "REL")] == [4, 0, 0]
        step = f["ENS_MAA/part"]["-0000000000000000001-0000000000000000001"]
        assert step["NOE/FAM"][()].tolist() == [1, 0, 0, 0, 2]
        cell_fams = f["FAS/part/ELEME"]
        assert {int(g.attrs["NUM"]) for g in cell_fams.values()} == {-1, -2, -3}
        # MED order [1, 3, 2, 4] and [2, 4, 3, 5], stored column by column.
        assert step["MAI/TE4/NOD"][()].tolist() == [1, 2, 3, 4, 2, 3, 4, 5]


def test_write_without_ids(tmp_path):
    med.write(tmp_path / "m.med", _two_blocks(), keep_ids=False)
    back = med.read(tmp_path / "m.med")
    assert "id" not in back.point_data
    assert all("id" not in b.cell_data for b in back.blocks)


def test_2d_points(tmp_path):
    mesh = mf.Mesh(np.array([[0, 0], [1, 0], [0, 1.0]]), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))])
    med.write(tmp_path / "m.med", mesh)
    back = med.read(tmp_path / "m.med")
    assert back.points.shape == (3, 2)
    assert_same(back, mesh)


def test_vector_and_tensor_data(tmp_path):
    rng = np.random.default_rng(0)
    mesh = mf.Mesh(
        rng.random((4, 3)),
        [mf.CellBlock("tet4", np.array([[0, 1, 2, 3]]), {"s": rng.random((1, 3, 3))})],
        point_data={"u": rng.random((4, 3)), "n": np.arange(4)},
    )
    med.write(tmp_path / "m.med", mesh)
    back = med.read(tmp_path / "m.med")
    np.testing.assert_array_equal(back.point_data["u"], mesh.point_data["u"])
    np.testing.assert_array_equal(back.point_data["n"], np.arange(4))
    np.testing.assert_array_equal(back.blocks[0].cell_data["s"], mesh.blocks[0].cell_data["s"].reshape(1, 9))


def test_names_too_long(tmp_path):
    mesh = mf.Mesh(np.eye(3), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))], point_sets={"x" * 81: np.array([0])})
    with pytest.raises(ValueError, match="longer than 80"):
        med.write(tmp_path / "m.med", mesh)
    with pytest.raises(ValueError, match="longer than 64"):
        med.write(tmp_path / "m.med", mesh, name="m" * 65)


def test_unsupported_cell_type(tmp_path):
    med.write(tmp_path / "m.med", mf.Mesh(np.eye(3), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))]))
    with h5py.File(tmp_path / "m.med", "r+") as f:
        mai = f["ENS_MAA/mesh/-0000000000000000001-0000000000000000001/MAI"]
        mai.move("TR3", "POG")
    with pytest.raises(ValueError, match="POG .polygon. has no meshferry cell type"):
        med.read(tmp_path / "m.med")


def test_interlace_mode(tmp_path):
    """MED >= 5 marks each array's layout: ILC 0 row by row (gmsh_box.med), 1 column by column."""
    mesh = _two_blocks()
    med.write(tmp_path / "m.med", mesh)
    with h5py.File(tmp_path / "m.med", "r+") as f:
        step = f["ENS_MAA/mesh/-0000000000000000001-0000000000000000001"]
        step["NOE/COO"].attrs["ILC"] = 1
        nod = step["MAI/TE4/NOD"]
        nod[...] = nod[()].reshape(4, 2).T.ravel()
        nod.attrs["ILC"] = 0
    assert_same(med.read(tmp_path / "m.med"), med.read(tmp_path / "m.med"))
    assert med.read(tmp_path / "m.med").blocks[0].cells.tolist() == [[0, 1, 2, 3], [1, 2, 3, 4]]
    with h5py.File(tmp_path / "m.med", "r+") as f:
        f["ENS_MAA/mesh/-0000000000000000001-0000000000000000001/NOE/COO"].attrs["ILC"] = 2
    with pytest.raises(ValueError, match="ILC=2"):
        med.read(tmp_path / "m.med")


def test_several_meshes_need_a_name(tmp_path):
    med.write(tmp_path / "m.med", mf.Mesh(np.eye(3), [mf.CellBlock("tri3", np.array([[0, 1, 2]]))]))
    with h5py.File(tmp_path / "m.med", "r+") as f:
        f.copy("ENS_MAA/mesh", "ENS_MAA/other")
    with pytest.raises(ValueError, match="several meshes"):
        med.read(tmp_path / "m.med")
    assert len(med.read(tmp_path / "m.med", mesh="other").blocks) == 1
    with pytest.raises(KeyError, match="no mesh 'nope'"):
        med.read(tmp_path / "m.med", mesh="nope")
