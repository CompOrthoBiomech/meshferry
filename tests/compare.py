"""Mesh equality for round-trip tests."""

from __future__ import annotations

import numpy as np

import meshferry as mf


def assert_same(a: mf.Mesh, b: mf.Mesh) -> None:
    np.testing.assert_array_equal(a.points, b.points)
    assert [x.type for x in a.blocks] == [x.type for x in b.blocks]
    for x, y in zip(a.blocks, b.blocks, strict=True):
        np.testing.assert_array_equal(x.cells, y.cells, err_msg=x.type)
        assert x.label == y.label, x.type
        assert x.cell_data.keys() == y.cell_data.keys()
        for k in x.cell_data:
            np.testing.assert_array_equal(x.cell_data[k], y.cell_data[k], err_msg=f"{x.type} {k}")
    assert a.point_data.keys() == b.point_data.keys()
    for k in a.point_data:
        np.testing.assert_array_equal(a.point_data[k], b.point_data[k])
    assert a.point_sets.keys() == b.point_sets.keys()
    for k in a.point_sets:
        np.testing.assert_array_equal(a.point_sets[k], b.point_sets[k])
    assert a.cell_sets.keys() == b.cell_sets.keys()
    for k in a.cell_sets:
        assert a.cell_sets[k].keys() == b.cell_sets[k].keys(), k
        for blk in a.cell_sets[k]:
            np.testing.assert_array_equal(a.cell_sets[k][blk], b.cell_sets[k][blk], err_msg=k)
