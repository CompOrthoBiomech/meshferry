"""Derive MED node order from gmsh's MED writer; check it against MEDCoupling.

    python derive_med.py      (needs gmsh with MED, h5py, medcoupling and meshferry)

1. For each cell type, gmsh gets one element with its nodes at Gmsh's reference positions
   (tags 1..k in Gmsh order) and writes it as MED; the connectivity MED stores (NOD) says
   which Gmsh node is in each MED slot, hence MED reference positions in meshferry's frame.
2. MEDCoupling (Salome's MED library) gets one cell of each type in the derived order:
   solids must have positive volume and not be reported badly oriented
   (findAndCorrectBadOriented3DCells); every quadratic edge from its own cell model
   (buildDescendingConnectivity, down to edges) must have its middle node at the midpoint;
   QUAD9 faces and HEXA27 their centre nodes at the centres. (MEDCoupling's
   GetDefaultReferenceCoordinatesOf tables are not used: they disagree with its own cell
   model, e.g. TRI6 repeats a node and HEXA20 orders corners the other way round.)
Writes derived_med.json: positions per type, MED type names, and any disagreement.
"""

from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path

import gmsh
import h5py
import numpy as np

from meshferry.cells import CELL_TYPES
from meshferry.node_order import _NODES

HERE = Path(__file__).parent

# meshferry type -> (MED type name, MED geometry code, MEDCoupling name)
MED = {
    "line2": ("SE2", 102, "NORM_SEG2"),
    "line3": ("SE3", 103, "NORM_SEG3"),
    "tri3": ("TR3", 203, "NORM_TRI3"),
    "tri6": ("TR6", 206, "NORM_TRI6"),
    "quad4": ("QU4", 204, "NORM_QUAD4"),
    "quad8": ("QU8", 208, "NORM_QUAD8"),
    "quad9": ("QU9", 209, "NORM_QUAD9"),
    "tet4": ("TE4", 304, "NORM_TETRA4"),
    "tet10": ("T10", 310, "NORM_TETRA10"),
    "pyra5": ("PY5", 305, "NORM_PYRA5"),
    "penta6": ("PE6", 306, "NORM_PENTA6"),
    "penta15": ("P15", 315, "NORM_PENTA15"),
    "hex8": ("HE8", 308, "NORM_HEXA8"),
    "hex20": ("H20", 320, "NORM_HEXA20"),
    "hex27": ("H27", 327, "NORM_HEXA27"),
}


def gmsh_to_med(name: str, tmp: Path) -> list[int]:
    """MED slot i holds Gmsh node perm[i]."""
    ct = CELL_TYPES[name]
    gmsh.clear()
    gmsh.model.add(name)
    entity = gmsh.model.addDiscreteEntity(ct.dimension)
    xyz = np.array(_NODES["gmsh"][name], float) / 2
    tags = list(range(1, ct.nodes + 1))
    gmsh.model.mesh.addNodes(ct.dimension, entity, tags, xyz.ravel().tolist())
    gmsh.model.mesh.addElementsByType(entity, ct.gmsh, [1], tags)
    path = tmp / f"{name}.med"
    gmsh.write(str(path))
    with h5py.File(path) as f:
        (mesh,) = f["ENS_MAA"].values()
        (step,) = mesh.values()
        group = step["MAI"][MED[name][0]]
        assert group.attrs["GEO"] == MED[name][1], (name, group.attrs["GEO"])
        nod = group["NOD"][()]
    assert sorted(nod.tolist()) == tags, (name, nod)
    return [int(t) - 1 for t in nod]


def medcoupling_check(name: str, positions: np.ndarray) -> list[str]:
    """Problems MEDCoupling's cell model finds with one cell of `name` whose nodes, in the
    derived MED order, sit at `positions`."""
    import medcoupling as mc

    ct = CELL_TYPES[name]
    geo = getattr(mc, MED[name][2])
    coords = mc.DataArrayDouble(positions.ravel().tolist(), len(positions), 3)
    cell = mc.MEDCouplingUMesh(name, ct.dimension)
    cell.setCoords(coords)
    cell.allocateCells(1)
    cell.insertNextCell(geo, list(range(len(positions))))
    cell.finishInsertingCells()
    problems = []
    if ct.dimension == 3:
        if cell.getMeasureField(False).getArray().getValues()[0] <= 0:
            problems.append("volume not positive")
        try:
            bad = cell.deepCopy().findAndCorrectBadOriented3DCells().getNumberOfTuples()
        except mc.InterpKernelException:  # not implemented for every type; volume sign stands
            bad = 0
        if bad:
            problems.append("MEDCoupling calls it badly oriented")
    # Quadratic edges: the middle node sits halfway between the ends.
    mesh = cell
    while mesh.getMeshDimension() > 1:
        mesh = mesh.buildDescendingConnectivity()[0]
        for i in range(mesh.getNumberOfCells()):
            nodes = mesh.getNodeIdsOfCell(i)
            kind = mesh.getTypeOfCell(i)
            x = positions[nodes]
            if kind == mc.NORM_QUAD9 and not np.allclose(x[8], x[:4].mean(axis=0)):
                problems.append(f"face {nodes}: centre node off the face centre")
    for i in range(mesh.getNumberOfCells()):
        nodes = mesh.getNodeIdsOfCell(i)
        if len(nodes) == 3 and not np.allclose(positions[nodes[2]], positions[nodes[:2]].mean(axis=0)):
            problems.append(f"edge {nodes}: middle node off the midpoint")
    if name == "hex27" and not np.allclose(positions[26], positions[:8].mean(axis=0)):
        problems.append("node 27 off the cell centre")
    if name == "quad9" and not np.allclose(positions[8], positions[:4].mean(axis=0)):
        problems.append("node 9 off the centre")
    if name in ("line3",) and not np.allclose(positions[2], positions[:2].mean(axis=0)):
        problems.append("node 3 off the midpoint")
    return problems


def main() -> None:
    warnings.simplefilter("ignore")
    positions, problems = {}, {}
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    with tempfile.TemporaryDirectory() as tmp:
        for name in MED:
            perm = gmsh_to_med(name, Path(tmp))
            positions[name] = [list(_NODES["gmsh"][name][i]) for i in perm]
            found = medcoupling_check(name, np.array(positions[name], float) / 2)
            if found:
                problems[name] = found
    gmsh.finalize()
    print("problems:", problems or "none")
    names = {k: v[0] for k, v in MED.items()}
    (HERE / "derived_med.json").write_text(
        json.dumps({"positions": positions, "med_names": names, "problems": problems}, indent=1)
    )


if __name__ == "__main__":
    main()
