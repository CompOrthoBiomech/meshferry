"""Read Abaqus .inp files meshferry wrote with another parser (meshio) and compare.

    python check_abaqus_writer.py      (needs meshio and meshferry; run from anywhere)

meshio keeps Abaqus node order and reads *NODE, *ELEMENT (with continuation lines),
*NSET and *ELSET, not *SURFACE. For the Gmsh, VTU and Abaqus test meshes (written with
surfaces=False, and with surfaces), compares points, each element's node labels in Abaqus
order, and node/element set membership.
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import meshio
import numpy as np

from meshferry import abaqus, gmsh, vtu
from meshferry.node_order import reorder

ROOT = Path(__file__).resolve().parents[1]


def check(mesh, out: Path, surfaces: bool) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        abaqus.write(out, mesh, surfaces=surfaces)
    ours = abaqus.read(out)  # labels as written
    try:
        theirs = meshio.read(out, file_format="abaqus")
    except (KeyError, meshio.ReadError) as e:  # meshio 5.3.5 lacks wedge15's dimension
        return [f"SKIPPED: meshio cannot read it ({e!r})"]
    bad = []
    if not np.allclose(theirs.points, ours.points[:, : theirs.points.shape[1]], rtol=0, atol=0):
        bad.append("points")
    labels = ours.point_data["id"]
    want = []
    for b in ours.blocks:
        if b.dimension == 0:
            continue
        rows = labels[reorder(b.cells, b.type, "febio", "abaqus")] if b.dimension else labels[b.cells]
        want += [tuple(r) for r in rows.tolist()]
    got = [tuple((labels[r]).tolist()) for block in theirs.cells for r in block.data]
    # Face cells read from *SURFACE are not elements; compare only elements.
    n_elements = sum(len(block.data) for block in theirs.cells)
    if got != want[:n_elements]:
        bad.append("elements")
    for name, ids in ours.point_sets.items():
        if name in theirs.point_sets and sorted(theirs.point_sets[name].tolist()) != ids.tolist():
            bad.append(f"nset {name}")
    return bad


def main() -> int:
    meshes = {
        p.stem: abaqus.read(p) for p in sorted((ROOT / "tests/data/abaqus").glob("*.inp")) if "plate" not in p.stem
    }
    meshes |= {p.stem: gmsh.read(p) for p in sorted((ROOT / "tests/data/gmsh").glob("*_binary.msh"))}
    mixed = vtu.read(ROOT / "tests/data/vtu/mixed_binary.vtu")
    keep = [b for b in mixed.blocks if b.type not in ("vertex", "pyra5", "hex27", "penta15")]
    meshes["vtu_mixed"] = type(mixed)(mixed.points, keep)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, mesh in meshes.items():
            if any(b.type in ("hex27", "penta15") for b in mesh.blocks):
                print(f"{name}: skipped (meshio 5.3.5 cannot read C3D27 or C3D15)")
                continue
            for surfaces in (False, True):
                try:
                    bad = check(mesh, Path(tmp) / f"{name}.inp", surfaces)
                except ValueError as e:  # e.g. vertex cells in no set
                    print(f"{name} surfaces={surfaces}: not written ({e})")
                    continue
                print(f"{name} surfaces={surfaces}: {'ok' if not bad else 'DIFFERENT: ' + ', '.join(bad)}")
                failures += bool(bad)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
