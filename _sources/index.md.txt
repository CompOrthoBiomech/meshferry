# meshferry

Slim, typed mesh file translation for finite element work, made for the FEBio community.

meshferry reads and writes Gmsh MSH 4.1, VTU, Abaqus .inp and MED meshes, and STL, PLY,
OBJ and VTP surfaces, into one `Mesh` object:

- points, cell blocks, point and cell data, named point and cell sets;
- FEBio-style cell type names (`tet10`, `hex20`, `tri3`, ...);
- 0-based connectivity in **FEBio node order**, whatever the file format, so meshes go
  straight into FEBio (pyfebio) without reordering.

It depends on numpy and h5py only.

```bash
pip install meshferry
```

```python
import meshferry as mf
from meshferry import gmsh, med

mesh = gmsh.read("knee.msh")
print([(b.type, len(b)) for b in mesh.blocks])
med.write("knee.med", mesh)
```

**Start with** [](usage.md): the mesh object and what each format keeps. **Reference:**
the [API](api.md). **Background:** the [design notes](design.md), including how each
format's node order was derived and checked.

```{toctree}
:hidden:

usage
api
design
```
