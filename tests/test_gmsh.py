"""Gmsh MSH 4.1 reader, against files gmsh wrote and what gmsh's API says is in them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import meshferry as mf
from meshferry import gmsh
from meshferry.cells import BY_GMSH
from meshferry.node_order import _NODES

DATA = Path(__file__).parent / "data" / "gmsh"
FIXTURES = sorted(p.stem for p in DATA.glob("*.msh"))


def _expected(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.fixture(scope="module", params=FIXTURES)
def case(request):
    return request.param, gmsh.read(DATA / f"{request.param}.msh"), _expected(request.param)


def test_nodes_and_their_tags(case):
    _, mesh, exp = case
    np.testing.assert_array_equal(mesh.point_data["id"], exp["node_tags"])
    np.testing.assert_allclose(mesh.points, exp["coords"], rtol=0, atol=1e-12)


def test_one_block_per_element_type_with_tags_and_entities(case):
    _, mesh, exp = case
    assert [b.type for b in mesh.blocks] == [BY_GMSH[int(t)].name for t in exp["elements"]]
    for block, (gmsh_type, e) in zip(mesh.blocks, exp["elements"].items(), strict=True):
        np.testing.assert_array_equal(block.cell_data["id"], e["tags"])
        np.testing.assert_array_equal(block.cell_data["gmsh:entity"], [ent for _, ent in e["entity"]])
        # Same nodes as gmsh reports, as a set per element (order is checked geometrically below).
        tags = mesh.point_data["id"][block.cells]
        assert [sorted(r) for r in tags.tolist()] == [sorted(r) for r in e["nodes"]], gmsh_type


def _linear(family: str, corners: np.ndarray, uvw: np.ndarray) -> np.ndarray:
    """Positions of reference points `uvw` (in the node_order frame, 0..1) interpolated
    linearly from an element's corner coordinates."""
    u, v, w = uvw.T
    c = corners
    if family in ("tri", "tet"):
        out = c[0] + np.outer(u, c[1] - c[0]) + np.outer(v, c[2] - c[0])
        return out + (np.outer(w, c[3] - c[0]) if family == "tet" else 0)
    if family == "quad":
        n = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]
    elif family == "hex":
        n = [(1 - u) * (1 - v) * (1 - w), u * (1 - v) * (1 - w), u * v * (1 - w), (1 - u) * v * (1 - w),
             (1 - u) * (1 - v) * w, u * (1 - v) * w, u * v * w, (1 - u) * v * w]  # fmt: skip
    elif family == "penta":
        a = 1 - u - v
        n = [a * (1 - w), u * (1 - w), v * (1 - w), a * w, u * w, v * w]
    else:
        raise ValueError(family)
    return np.stack(n, axis=1) @ c


FAMILY = {"tri": ("tri", 3), "qua": ("quad", 4), "tet": ("tet", 4), "pen": ("penta", 6), "hex": ("hex", 8)}


def test_nodes_sit_where_febio_numbering_puts_them(case):
    """Straight-sided elements: every node is at its FEBio reference position mapped
    through the element's corners. Catches any wrong node permutation."""
    _, mesh, _ = case
    checked = 0
    for block in mesh.blocks:
        if block.dimension == 0 or block.type.startswith("line"):
            continue
        family, n_corners = FAMILY[block.type[:3]]
        ref = np.array(_NODES["febio"][block.type], dtype=float) / 2
        for cell in block.cells:
            x = mesh.points[cell]
            np.testing.assert_allclose(_linear(family, x[:n_corners], ref), x, atol=1e-9, err_msg=block.type)
            checked += 1
    assert checked


def test_solid_elements_have_positive_volume(case):
    _, mesh, _ = case
    for _, block in mesh.blocks_of_dimension(3):
        x = mesh.points[block.cells]
        if block.type.startswith("tet"):
            j = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=1)
        elif block.type.startswith("hex"):
            j = np.stack([x[:, 1] - x[:, 0], x[:, 3] - x[:, 0], x[:, 4] - x[:, 0]], axis=1)
        else:  # penta: triangle 0-1-2, then up to 3
            j = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=1)
        assert np.all(np.linalg.det(j) > 0), block.type


def test_physical_groups_become_sets(case):
    _, mesh, exp = case
    ids = {b: blk.cell_data["id"] for b, blk in enumerate(mesh.blocks)}
    for group in exp["physical"]:
        name = group["name"] or f"physical_{group['dim']}_{group['tag']}"
        expected = {
            tag
            for e in exp["elements"].values()
            for tag, (dim, ent) in zip(e["tags"], e["entity"], strict=True)
            if dim == group["dim"] and ent in group["entities"]
        }
        got = {int(t) for b, idx in mesh.cell_sets[name].items() for t in ids[b][idx]}
        assert got == expected, name
        if group["dim"] == 0:
            assert len(mesh.point_sets[name]) == len(expected)


def test_ascii_and_binary_files_read_the_same():
    a, b = gmsh.read(DATA / "boxes_tet10_ascii.msh"), gmsh.read(DATA / "boxes_tet10_binary.msh")
    np.testing.assert_allclose(a.points, b.points, rtol=0, atol=1e-12)  # ASCII keeps 16 digits
    assert [x.type for x in a.blocks] == [x.type for x in b.blocks]
    for x, y in zip(a.blocks, b.blocks, strict=True):
        np.testing.assert_array_equal(x.cells, y.cells)
    assert a.cell_sets.keys() == b.cell_sets.keys()


def test_overlapping_and_unnamed_groups():
    mesh = gmsh.read(DATA / "boxes_tet10_ascii.msh")
    solid, lower, upper = (mesh.cell_set(n) for n in ("solid", "lower", "upper"))
    assert sum(len(c) for _, c in solid) == sum(len(c) for _, c in lower) + sum(len(c) for _, c in upper)
    assert "physical_1_6" in mesh.cell_sets or any(k.startswith("physical_1_") for k in mesh.cell_sets)
    np.testing.assert_array_equal(mesh.points[mesh.point_sets["origin"]], [[0, 0, 0]])


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "m.msh"
    p.write_text(text)
    return p


MINIMAL = """$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 3 1 3
2 1 0 3
1
2
3
0 0 0
1 0 0
0 1 0
$EndNodes
$Elements
1 1 1 1
2 1 {etype} 1
1 1 2 {third}
$EndElements
"""


def test_a_minimal_file_without_entities(tmp_path):
    mesh = gmsh.read(_write(tmp_path, MINIMAL.format(etype=2, third=3)))
    assert [b.type for b in mesh.blocks] == ["tri3"] and mesh.blocks[0].cells.tolist() == [[0, 1, 2]]
    assert not mesh.cell_sets


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", "MSH 2.2 is not supported"),
        ("hello\n", "not a Gmsh MSH file"),
        (MINIMAL.format(etype=2, third=9), "node tag 9"),
        (MINIMAL.format(etype=99, third=3), "element type 99"),
        (MINIMAL.replace("1 3 1 3\n", "1 4 1 3\n"), "says 4 nodes"),
    ],
)
def test_bad_files_fail_clearly(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        gmsh.read(_write(tmp_path, text))


def test_truncated_binary_fails_clearly(tmp_path):
    data = (DATA / "box_hex20_binary.msh").read_bytes()
    p = tmp_path / "cut.msh"
    p.write_bytes(data[: data.index(b"$EndNodes") - 100])
    with pytest.raises(ValueError, match="ends in the middle|does not end"):
        gmsh.read(p)


def test_mesh_is_a_meshferry_mesh():
    assert isinstance(gmsh.read(DATA / "slab_penta6_ascii.msh"), mf.Mesh)
