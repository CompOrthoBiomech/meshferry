"""The Mesh / CellBlock model and the cell type table."""

from __future__ import annotations

import numpy as np
import pytest

import meshferry as mf
from meshferry.cells import BY_GMSH, BY_VTK

# Two hexes stacked in z, sharing a face.
POINTS = np.array(
    [(x, y, z) for z in (0, 1, 2) for y in (0, 1) for x in (0, 1)],
    dtype=float,
)
HEXES = np.array([[0, 1, 3, 2, 4, 5, 7, 6], [4, 5, 7, 6, 8, 9, 11, 10]])
ENDS = np.array([[0, 2, 3, 1], [8, 9, 11, 10]])


def _mesh() -> mf.Mesh:
    return mf.Mesh(
        points=POINTS,
        blocks=[mf.CellBlock("hex8", HEXES, {"id": np.array([1, 2])}), mf.CellBlock("quad4", ENDS)],
        point_sets={"bottom": np.array([0, 1, 2, 3])},
        cell_sets={"lower": {0: np.array([0])}, "ends": {1: np.array([0, 1])}},
    )


def test_cell_type_ids_are_unique_and_consistent():
    assert len(BY_VTK) == len(BY_GMSH) == len(mf.CELL_TYPES)
    assert {c.dimension for c in mf.CELL_TYPES.values()} == {0, 1, 2, 3}
    assert mf.cell_type("hex27").nodes == 27 and BY_VTK[29].name == "hex27" and BY_GMSH[12].name == "hex27"
    with pytest.raises(ValueError, match="unknown cell type 'hexahedron'"):
        mf.cell_type("hexahedron")


def test_mesh_holds_blocks_sets_and_data():
    m = _mesh()
    assert m.points.dtype == np.float64 and m.blocks[0].cells.dtype == np.int64
    assert [(i, b.type) for i, b in m.blocks_of_dimension(2)] == [(1, "quad4")]
    ((block, cells),) = m.cell_set("lower")
    assert block.type == "hex8"
    np.testing.assert_array_equal(cells, HEXES[:1])
    with pytest.raises(KeyError, match="no cell set 'middle'"):
        m.cell_set("middle")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"blocks": [mf.CellBlock("hex8", HEXES + 100)]}, "outside"),
        ({"point_data": {"t": np.zeros(3)}}, "3 rows for 12 points"),
        ({"point_sets": {"s": np.array([99])}}, "point set 's'"),
        ({"blocks": [mf.CellBlock("hex8", HEXES)], "cell_sets": {"s": {1: np.array([0])}}}, "block 1"),
        ({"blocks": [mf.CellBlock("hex8", HEXES)], "cell_sets": {"s": {0: np.array([5])}}}, "outside block 0"),
    ],
)
def test_mesh_rejects_inconsistent_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        mf.Mesh(points=POINTS, **kwargs)


def test_block_shape_and_data_are_checked():
    with pytest.raises(ValueError, match=r"\(n, 8\)"):
        mf.CellBlock("hex8", HEXES[:, :4])
    with pytest.raises(TypeError, match="integer"):
        mf.CellBlock("hex8", HEXES.astype(float))
    with pytest.raises(ValueError, match="1 rows for 2 hex8 cells"):
        mf.CellBlock("hex8", HEXES, {"id": np.array([1])})


def test_block_label():
    assert mf.CellBlock("tri3", np.array([[0, 1, 2]])).label is None
    assert mf.CellBlock("tri3", np.array([[0, 1, 2]]), label="S3R").label == "S3R"
    with pytest.raises(TypeError, match="label must be a string"):
        mf.CellBlock("tri3", np.array([[0, 1, 2]]), label=3)  # ty: ignore[invalid-argument-type]
