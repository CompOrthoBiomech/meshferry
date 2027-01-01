"""Write src/meshferry/node_order.py's coordinate tables from derived.json.

derived.json comes from derive.py (needs vtk, gmsh, meshio) and febio_nodes.txt
(from febio_harness.py, which compiles FEBio's own shape functions); derived_abaqus.json
from derive_abaqus.py (gmsh's Abaqus writer, checked against CalculiX); derived_med.json
from derive_med.py (gmsh's MED writer, checked with MEDCoupling's cell model). See README.md.
"""

import json
import pathlib

here = pathlib.Path(__file__).parent
d = json.loads((here / "derived.json").read_text())


def doubled(points):
    out = []
    for p in points:
        q = tuple(round(2 * x, 9) for x in p)
        assert all(float(v).is_integer() for v in q), p
        out.append(tuple(int(v) for v in q))
    return tuple(out)


tables = {"febio": {}, "vtk": {}, "gmsh": {}}
for name, r in d.items():
    vtk = [tuple(p) for p in r["vtk_nodes"]]
    tables["vtk"][name] = doubled(vtk)
    tables["febio"][name] = doubled(r["febio_nodes"])
    g2v = r["gmsh_to_vtk"]  # vtk[i] == gmsh[g2v[i]]
    gmsh = [None] * len(vtk)
    for i, j in enumerate(g2v):
        gmsh[j] = vtk[i]
    tables["gmsh"][name] = doubled(gmsh)

abaqus = json.loads((here / "derived_abaqus.json").read_text())
assert not abaqus["problems"], abaqus["problems"]
tables["abaqus"] = {n: tuple(map(tuple, abaqus["positions"][n])) for n in tables["febio"] if n in abaqus["positions"]}
med = json.loads((here / "derived_med.json").read_text())
assert not med["problems"], med["problems"]
tables["med"] = {n: tuple(map(tuple, med["positions"][n])) for n in tables["febio"] if n in med["positions"]}

lines = []
for fmt, types in tables.items():
    lines.append(f'    "{fmt}": {{')
    for name, pts in types.items():
        lines.append(f'        "{name}": {pts},')
    lines.append("    },")
print("\n".join(lines))
