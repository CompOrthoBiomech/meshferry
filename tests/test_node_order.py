"""Node order tables and the permutations between formats."""

from __future__ import annotations

import numpy as np
import pytest

import meshferry as mf
from meshferry.node_order import _NODES, FORMATS, permutation, reorder

TYPES = [t for t in mf.CELL_TYPES if t in _NODES["febio"]]


@pytest.mark.parametrize("fmt", FORMATS)
def test_tables_cover_the_same_types_with_distinct_nodes(fmt):
    assert set(_NODES[fmt]) == set(_NODES["febio"])
    for name, nodes in _NODES[fmt].items():
        assert len(nodes) == mf.cell_type(name).nodes, (fmt, name)
        assert len(set(nodes)) == len(nodes), (fmt, name)
        assert set(nodes) == set(_NODES["febio"][name]), f"{fmt} {name}: not the same reference element"


@pytest.mark.parametrize("name", TYPES)
def test_formats_agree_on_corner_nodes(name):
    corners = {"lin": 2, "tri": 3, "qua": 4, "tet": 4, "pyr": 5, "pen": 6, "hex": 8}[name[:3]]
    for fmt in FORMATS:
        np.testing.assert_array_equal(permutation(name, fmt)[:corners], np.arange(corners), err_msg=f"{fmt} {name}")


def test_vtk_differs_from_febio_only_in_hex27_face_centres():
    for name in TYPES:
        expected = list(range(mf.cell_type(name).nodes))
        if name == "hex27":
            expected[20:24] = [22, 21, 23, 20]
        assert permutation(name, "vtk").tolist() == expected, name


# Independent check: meshio 5.3.5's Gmsh -> VTK permutations (meshio/gmsh/common.py),
# written from the Gmsh and VTK manuals; every other type is the same in both.
MESHIO_GMSH_TO_VTK = {
    "tet10": [0, 1, 2, 3, 4, 5, 6, 7, 9, 8],
    "hex20": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15],
    "hex27": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15, 22, 23, 21, 24, 20, 25, 26],
    "penta15": [0, 1, 2, 3, 4, 5, 6, 9, 7, 12, 14, 13, 8, 10, 11],
}


@pytest.mark.parametrize("name", TYPES)
def test_gmsh_to_vtk_matches_meshio(name):
    expected = MESHIO_GMSH_TO_VTK.get(name, list(range(mf.cell_type(name).nodes)))
    assert permutation(name, "gmsh", "vtk").tolist() == expected


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("fmt", ["vtk", "gmsh"])
def test_reorder_round_trips(name, fmt):
    n = mf.cell_type(name).nodes
    cells = np.arange(2 * n).reshape(2, n)
    np.testing.assert_array_equal(reorder(reorder(cells, name, fmt), name, "febio", fmt), cells)


def test_unknown_formats_and_types_fail_clearly():
    with pytest.raises(ValueError, match="unknown node order 'abaqus'"):
        permutation("hex8", "abaqus")
    with pytest.raises(ValueError, match=r"no \w+ node order for vertex"):
        permutation("vertex", "vtk")
