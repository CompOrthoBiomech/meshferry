"""Node-order check shared by the format tests: on straight-sided elements every node must
sit at its FEBio reference position mapped linearly through the element's corners."""

from __future__ import annotations

import numpy as np

import meshferry as mf
from meshferry.node_order import _NODES


def _linear(family: str, corners: np.ndarray, uvw: np.ndarray) -> np.ndarray:
    """Positions of reference points `uvw` (in the node_order frame, 0..1) interpolated
    linearly from an element's corner coordinates."""
    u, v, w = uvw.T
    c = corners
    if family in ("tri", "tet"):
        out = c[0] + np.outer(u, c[1] - c[0]) + np.outer(v, c[2] - c[0])
        return out + (np.outer(w, c[3] - c[0]) if family == "tet" else 0)
    if family == "line":
        n = [1 - u, u]
    elif family == "quad":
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


FAMILY = {
    "lin": ("line", 2),
    "tri": ("tri", 3),
    "qua": ("quad", 4),
    "tet": ("tet", 4),
    "pen": ("penta", 6),
    "hex": ("hex", 8),
}


def check_node_positions(mesh: mf.Mesh) -> set[str]:
    """Assert every node of every (non-vertex, non-pyramid) cell is where FEBio's numbering
    puts it; returns the cell types checked. pyra5 has corners only, nothing to check."""
    checked = set()
    for block in mesh.blocks:
        if block.dimension == 0 or block.type == "pyra5":
            continue
        family, n_corners = FAMILY[block.type[:3]]
        ref = np.array(_NODES["febio"][block.type], dtype=float) / 2
        for cell in block.cells:
            x = mesh.points[cell]
            np.testing.assert_allclose(_linear(family, x[:n_corners], ref), x, atol=1e-9, err_msg=block.type)
        checked.add(block.type)
    return checked
