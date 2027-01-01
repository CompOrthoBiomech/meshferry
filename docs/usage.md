# Using meshferry

## The mesh object

Every reader returns a `meshferry.Mesh`, and every writer takes one.

```python
import numpy as np
import meshferry as mf

mesh = mf.Mesh(
    points=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]),
    blocks=[mf.CellBlock("tet4", np.array([[0, 1, 2, 3]]), cell_data={"region": np.array([1])})],
    point_data={"temperature": np.zeros(4)},
    point_sets={"base": np.array([0, 1, 2])},
    cell_sets={"all": {0: np.array([0])}},
)
```

- `points`: (n, 3) or (n, 2) floats.
- `blocks`: cells of one type each, `cells` (cells, nodes per cell) of 0-based point
  indices in FEBio node order. `cell_data` arrays have one row per cell of the block.
  `label` optionally keeps the source format's own element name where the type alone is
  ambiguous (Abaqus `C3D8R` vs `C3D8`).
- `point_data`: arrays with one row per point.
- `point_sets`: name -> point indices.
- `cell_sets`: name -> {block index: cell indices in that block}; a set may span blocks.

`Mesh` and `CellBlock` are frozen and checked when made: wrong shapes, indices out of range
or sets pointing at missing blocks fail at once. Original node and element numbers are
kept as `point_data["id"]` and `cell_data["id"]`, and writers reuse them.

Cell types: `vertex`, `line2`, `line3`, `tri3`, `tri6`, `quad4`, `quad8`, `quad9`,
`tet4`, `tet10`, `pyra5`, `penta6`, `penta15`, `hex8`, `hex20`, `hex27`.

## Formats

Each format is a module with `read(path)` and `write(path, mesh, ...)`.

| Module | Format | Keeps |
|---|---|---|
| `meshferry.gmsh` | Gmsh MSH 4.1, ASCII and binary | node and element tags, physical groups as sets, entities |
| `meshferry.vtu` | VTK XML UnstructuredGrid | point and cell data; sets as `set:<name>` arrays |
| `meshferry.abaqus` | Abaqus .inp | node and element numbers, `*NSET`/`*ELSET`, element `*SURFACE`s; parts and instances flattened |
| `meshferry.med` | MED (Salome, code_aster) | node and cell groups, numbers, per-node and per-cell fields |
| `meshferry.vtp` | VTK XML PolyData | vertex, line2, tri3, quad4; data and sets as in VTU |
| `meshferry.stl` | STL, ASCII and binary | tri3; named ASCII solids as sets |
| `meshferry.ply` | PLY, ASCII and binary | tri3, quad4; vertex and face properties as data |
| `meshferry.obj` | Wavefront OBJ | vertex, line2, tri3, quad4; groups as sets |

Writers never drop or convert cells silently: a cell type the format cannot hold is an
error (write a tet mesh's triangle blocks to STL, not the whole mesh). Data or sets a
format cannot store are left out with a warning.

```python
from meshferry import abaqus, stl

mesh = abaqus.read("femur.inp")
surface = mf.Mesh(mesh.points, [b for b in mesh.blocks if b.type == "tri3"])
stl.write("femur_surface.stl", surface)
```

## Node order

Inside meshferry, every cell's nodes are in FEBio's order. Readers convert from the
file's order and writers back, with tables derived from each format's own code (see
[](design.md)). To convert connectivity yourself:

```python
from meshferry.node_order import reorder

vtk_cells = reorder(block.cells, "hex27", "febio", "vtk")
```
