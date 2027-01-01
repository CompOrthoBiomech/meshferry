"""MED cell type names (the HDF5 group names under ``MAI``) and geometry codes."""

from __future__ import annotations

#: meshferry type -> (MED name, MED geometry code ``GEO``).
MED_TYPES: dict[str, tuple[str, int]] = {
    "vertex": ("PO1", 1),
    "line2": ("SE2", 102),
    "line3": ("SE3", 103),
    "tri3": ("TR3", 203),
    "tri6": ("TR6", 206),
    "quad4": ("QU4", 204),
    "quad8": ("QU8", 208),
    "quad9": ("QU9", 209),
    "tet4": ("TE4", 304),
    "tet10": ("T10", 310),
    "pyra5": ("PY5", 305),
    "penta6": ("PE6", 306),
    "penta15": ("P15", 315),
    "hex8": ("HE8", 308),
    "hex20": ("H20", 320),
    "hex27": ("H27", 327),
}

#: MED name -> meshferry type.
BY_MED = {med: name for name, (med, _) in MED_TYPES.items()}

#: MED cell types meshferry has no counterpart for (decision 2: refuse them).
UNSUPPORTED = {
    "SE4": "4-node line",
    "TR7": "7-node triangle",
    "T14": "14-node tetrahedron",
    "P13": "13-node pyramid",
    "P18": "18-node penta",
    "P40": "40-node penta",
    "POG": "polygon",
    "QPG": "quadratic polygon",
    "POE": "polyhedron",
}

#: HDF5 group of the one (unsteady-free) mesh step every writer uses: dt and it both -1.
NO_STEP = "-0000000000000000001-0000000000000000001"
NO_PROFILE = "MED_NO_PROFILE_INTERNAL"
#: Field value types (``TYP`` of a ``CHA`` group).
FLOAT64, INT32, INT64 = 6, 24, 26
#: Fixed name lengths.
NAME, SHORT, GROUP = 64, 16, 80
