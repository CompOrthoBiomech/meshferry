"""Node order tables and the permutations between formats."""

from __future__ import annotations

import numpy as np
import pytest

import meshferry as mf
from meshferry.node_order import _NODES, FORMATS, permutation, reorder

TYPES = [t for t in mf.CELL_TYPES if t in _NODES["febio"]]


MISSING = {"abaqus": {"pyra5"}}  # no tool writes C3D5 to derive it from


@pytest.mark.parametrize("fmt", FORMATS)
def test_tables_cover_the_same_types_with_distinct_nodes(fmt):
    assert set(_NODES[fmt]) == set(_NODES["febio"]) - MISSING.get(fmt, set())
    for name, nodes in _NODES[fmt].items():
        assert len(nodes) == mf.cell_type(name).nodes, (fmt, name)
        assert len(set(nodes)) == len(nodes), (fmt, name)
        assert set(nodes) == set(_NODES["febio"][name]), f"{fmt} {name}: not the same reference element"


@pytest.mark.parametrize("name", TYPES)
def test_formats_agree_on_corner_nodes(name):
    corners = {"lin": 2, "tri": 3, "qua": 4, "tet": 4, "pyr": 5, "pen": 6, "hex": 8}[name[:3]]
    for fmt in FORMATS:
        if name in MISSING.get(fmt, ()) or fmt == "med":
            continue  # MED reverses the bottom face: test_med_differs_from_febio_in_every_3d_cell
        expected = [0, 2] if (fmt, name) == ("abaqus", "line3") else list(range(corners))
        np.testing.assert_array_equal(permutation(name, fmt)[:corners], expected, err_msg=f"{fmt} {name}")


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
@pytest.mark.parametrize("fmt", ["vtk", "gmsh", "med"])
def test_reorder_round_trips(name, fmt):
    n = mf.cell_type(name).nodes
    cells = np.arange(2 * n).reshape(2, n)
    np.testing.assert_array_equal(reorder(reorder(cells, name, fmt), name, "febio", fmt), cells)


def test_unknown_formats_and_types_fail_clearly():
    with pytest.raises(ValueError, match="unknown node order 'ansys'"):
        permutation("hex8", "ansys")
    with pytest.raises(ValueError, match="no abaqus node order for pyra5"):
        permutation("pyra5", "abaqus")
    with pytest.raises(ValueError, match="no abaqus node order for pyra5"):
        reorder(np.zeros((1, 5)), "pyra5", "febio", "abaqus")


def test_a_vertex_has_nothing_to_permute():
    for fmt in FORMATS:
        assert permutation("vertex", fmt).tolist() == [0]


def test_abaqus_differs_from_febio_only_in_line3_and_hex27():
    """line3: Abaqus numbers the midpoint 2nd (T3D3, B32). hex27: Abaqus node 21 is the
    centroid and 22..27 the centres of faces S1..S6 (z-, z+, y-, x+, y+, x-); FEBio has
    the face centres first (y-, x+, y+, x-, z-, z+), then the centroid."""
    for name in TYPES:
        if name == "pyra5":
            continue
        expected = list(range(mf.cell_type(name).nodes))
        if name == "line3":
            expected = [0, 2, 1]
        if name == "hex27":
            expected[20:] = [23, 24, 25, 26, 21, 22, 20]
        assert permutation(name, "abaqus").tolist() == expected, name


def test_med_differs_from_febio_in_every_3d_cell():
    """MED numbers the bottom face of 3D cells the other way round (so its normal points
    into the cell); lines and 2D cells match FEBio."""
    bottom_reversed = {
        "tet4": [0, 2, 1, 3],
        "tet10": [0, 2, 1, 3, 6, 5, 4, 7, 9, 8],
        "pyra5": [0, 3, 2, 1, 4],
        "penta6": [0, 2, 1, 3, 5, 4],
        "penta15": [0, 2, 1, 3, 5, 4, 8, 7, 6, 11, 10, 9, 12, 14, 13],
        "hex8": [0, 3, 2, 1, 4, 7, 6, 5],
        "hex20": [0, 3, 2, 1, 4, 7, 6, 5, 11, 10, 9, 8, 15, 14, 13, 12, 16, 19, 18, 17],
        "hex27": [0, 3, 2, 1, 4, 7, 6, 5, 11, 10, 9, 8, 15, 14, 13, 12, 16, 19, 18, 17, 24, 23, 22, 21, 20, 25, 26],
    }
    for name in TYPES:
        expected = bottom_reversed.get(name, list(range(mf.cell_type(name).nodes)))
        assert permutation(name, "med").tolist() == expected, name
