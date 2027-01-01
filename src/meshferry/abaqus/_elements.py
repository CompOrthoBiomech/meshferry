"""Abaqus element names and element faces.

Names: the element library (Abaqus Analysis User's Guide, "Element libraries"). Every
name maps to one meshferry cell type by its topology; formulation letters (R, H, I, M, T,
...) do not change node order.

Faces: solid faces S1..S6, corners in outward order, as CalculiX (which numbers faces as
Abaqus does) lists them in addimdnodedload.f (data ifaceq, ifacet, ifacew); copied from
tools/node_orders/derived_abaqus.json. Each face's full node list (midside and face-centre
nodes) is found from the FEBio reference positions, so it needs no table of its own.
"""

from __future__ import annotations

import re
from functools import cache

import numpy as np

from ..cells import CellType, cell_type
from ..node_order import _NODES

# (pattern, {node count or digit: meshferry type}); the first match wins.
_PATTERNS: list[tuple[re.Pattern[str], dict[str, str]]] = [
    (
        re.compile(r"(?:C|DC|AC|DCC|Q|COH)3D(4|5|6|8|10|15|20|27)(?![0-9])[A-Z]*"),
        {
            "4": "tet4",
            "5": "pyra5",
            "6": "penta6",
            "8": "hex8",
            "10": "tet10",
            "15": "penta15",
            "20": "hex20",
            "27": "hex27",
        },
    ),
    (re.compile(r"SC(6|8)R[A-Z]*"), {"6": "penta6", "8": "hex8"}),
    (re.compile(r"STRI(3|65)"), {"3": "tri3", "65": "tri6"}),
    (
        re.compile(r"(?:CPS|CPE|CPEG|CAX|CGAX|DC2D|DCAX|AC2D|ACAX|COH2D|COHAX)(3|4|6|8)(?![0-9])[A-Z]*"),
        {"3": "tri3", "4": "quad4", "6": "tri6", "8": "quad8"},
    ),
    (
        re.compile(r"(?:S|DS|M3D|R3D|SFM3D)(3|4|6|8|9)(?:R|RS|R5|S|R5|T)?"),
        {"3": "tri3", "4": "quad4", "6": "tri6", "8": "quad8", "9": "quad9"},
    ),
    (re.compile(r"T[23]D(2|3)[A-Z]*"), {"2": "line2", "3": "line3"}),
    (re.compile(r"(?:B|PIPE)[23](1|2|3)[A-Z]*"), {"1": "line2", "2": "line3", "3": "line2"}),
    (re.compile(r"(?:DC1D|SAX|MAX|R2D|RB2D|RB3D)(1|2|3)"), {"1": "line2", "2": "line2", "3": "line3"}),
]

#: Written when the caller does not say (`element_types=` in `write`).
DEFAULT_NAMES = {
    "line2": "T3D2",
    "line3": "T3D3",
    "tri3": "S3",
    "tri6": "STRI65",
    "quad4": "S4",
    "quad8": "S8R",
    "quad9": "S9R5",
    "tet4": "C3D4",
    "tet10": "C3D10",
    "penta6": "C3D6",
    "penta15": "C3D15",
    "hex8": "C3D8",
    "hex20": "C3D20",
    "hex27": "C3D27",
}

# SAX1 / MAX1 are 2-node, SAX2 / MAX2 3-node; R2D2 etc. 2-node.
_LINE_NODES = {"SAX1": "line2", "MAX1": "line2", "SAX2": "line3", "MAX2": "line3"}


@cache
def element_type(name: str) -> CellType:
    """The meshferry cell type of an Abaqus element name (case-insensitive)."""
    upper = name.upper()
    if upper in _LINE_NODES:
        return cell_type(_LINE_NODES[upper])
    for pattern, types in _PATTERNS:
        m = pattern.fullmatch(upper)
        if m:
            ct = cell_type(types[m.group(1)])
            if ct.name not in _NODES["abaqus"]:
                raise ValueError(f"Abaqus element type {name} ({ct.name}) is not supported: no Abaqus node order")
            return ct
    raise ValueError(f"Abaqus element type {name} is not supported")


# CalculiX / Abaqus faces S1.., corners outward, 1-based Abaqus node numbers.
_CORNERS = {
    "hex": ((4, 3, 2, 1), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8)),
    "tet": ((1, 3, 2), (1, 2, 4), (2, 3, 4), (1, 4, 3)),
    "penta": ((1, 3, 2), (4, 5, 6), (1, 2, 5, 4), (2, 3, 6, 5), (4, 6, 3, 1)),
}
_FAMILY = {"hex8": "hex", "hex20": "hex", "hex27": "hex", "tet4": "tet", "tet10": "tet", "penta6": "penta",
           "penta15": "penta"}  # fmt: skip
_ORDER = {"hex8": 1, "tet4": 1, "penta6": 1, "hex20": 2, "tet10": 2, "penta15": 2, "hex27": 3}


def _face_type(corners: int, order: int) -> str:
    return {(3, 1): "tri3", (4, 1): "quad4", (3, 2): "tri6", (4, 2): "quad8", (3, 3): "tri6", (4, 3): "quad9"}[
        (corners, order)
    ]


def _complete(positions: np.ndarray, corners: list[int], order: int) -> tuple[str, tuple[int, ...]]:
    """A face from its corner nodes: (cell type, nodes in FEBio order for that type)."""
    where = {tuple(p): i for i, p in enumerate(positions.tolist())}
    c = positions[corners]
    nodes = list(corners)
    if order > 1:
        for k in range(len(corners)):
            nodes.append(where[tuple(((c[k] + c[(k + 1) % len(corners)]) // 2).tolist())])
    face = _face_type(len(corners), order)
    if face == "quad9":
        nodes.append(where[tuple((c.sum(axis=0) // 4).tolist())])
    return face, tuple(nodes)


@cache
def solid_faces(name: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Faces S1.. of a solid cell type: (face cell type, 0-based nodes of the element in
    FEBio order, the face's nodes in FEBio order for its type, outward)."""
    if name not in _FAMILY:
        raise ValueError(f"{name} has no Abaqus faces (surfaces on {name} are not supported)")
    positions = np.array(_NODES["febio"][name])
    abaqus = np.array(_NODES["abaqus"][name])
    febio_index = {tuple(p): i for i, p in enumerate(positions.tolist())}
    to_febio = [febio_index[tuple(p)] for p in abaqus.tolist()]
    return tuple(
        _complete(positions, [to_febio[i - 1] for i in corners], _ORDER[name]) for corners in _CORNERS[_FAMILY[name]]
    )


@cache
def shell_sides(name: str) -> tuple[tuple[str, tuple[int, ...]], tuple[str, tuple[int, ...]]]:
    """(SPOS, SNEG) of a shell / membrane cell type: the element itself, and reversed."""
    positions = np.array(_NODES["febio"][name])
    corners = list(range(3 if name.startswith("tri") else 4))
    order = {"tri3": 1, "quad4": 1, "tri6": 2, "quad8": 2, "quad9": 3}[name]
    reverse = [corners[0], *corners[:0:-1]]
    return _complete(positions, corners, order), _complete(positions, reverse, order)
