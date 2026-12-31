# meshferry design

## Why
meshio (last release 5.3.5, January 2024) is unmaintained. Its VTU reader fails on Python
3.13.13 and later: it decodes each appended array through to the end of `<AppendedData>`
and relied on `base64.b64decode` stopping at the first `=` padding, which it no longer does.
Its maintained fork, meshlane, still has that bug (December 2026; the open fix,
simvia-tech/meshlane#55, covers only uncompressed data). meshio's API is also awkward for
finite element work: `cells_dict` / `cell_sets_dict`, private `meshio._mesh.topological_dimension`,
VTK-style cell names (`hexahedron20`) that every FE user then maps to their solver's.

meshferry is a small replacement for our own needs and the FEBio community's: the formats
FE meshes actually travel in, a typed mesh object, and few dependencies (numpy, h5py).

## Scope
| Format | Read | Write | Notes |
|---|---|---|---|
| Gmsh MSH 4.1 (ASCII, binary) | yes | yes | physical groups -> point/cell sets. MSH 2.2 read later, if asked for |
| VTU (VTK XML unstructured grid) | yes | yes | ASCII, inline and appended; raw or base64; zlib or lzma; UInt32/UInt64 headers. Each array decoded to its own length |
| Legacy VTK (.vtk 4.2/5.1) | later | later | |
| Abaqus .inp | yes | yes | the mesh subset: `*NODE`, `*ELEMENT`, `*NSET`, `*ELSET` (incl. `GENERATE`), element-based `*SURFACE`, `*INCLUDE`, Part/Assembly/Instance flattened |
| MED (Salome, code_aster; HDF5) | yes | yes | MED 3.x/4.x; families -> named point/cell groups |

Not in scope: XDMF / time series, solver input decks beyond the mesh (FEBio `.feb` is pyfebio's job).

## The mesh object (`meshferry.Mesh`)
- `points`: (n, 2 or 3) float64.
- `blocks`: list of `CellBlock(type, cells, cell_data)`, in file order. `type` is a FEBio-style
  name (`tet4`, `hex20`, `tri3`, ...; `meshferry.cells`). `cells` is (n, nodes) int64,
  **0-based, VTK node order**. Readers permute their format's order into it; writers back.
- `point_data`: name -> (n, ...) array. Cell data lives on its block.
- `point_sets`: name -> point indices. `cell_sets`: name -> {block index: cell indices}.
- Frozen dataclasses, validated on construction (shapes, index ranges, row counts).

Why these choices:
- **VTK node order** is the de facto exchange order and what kneemesh writes; one canonical
  order means one permutation per format, kept next to that format's reader.
- **FEBio names** are what our users write in models, so no mapping table in user code.
- **Sets keyed by block** keep a set that spans types (a Gmsh physical group of tets and
  prisms) without copying connectivity.

## Open questions
1. Element-based surfaces (Abaqus `*SURFACE`, element + face id): convert to explicit face
   blocks at read time (simple for users, loses the element link), or keep a
   `FaceSet(block, cells, local_face)` type (exact, one more concept)?
2. Writing a mesh whose cell types a format can't hold (e.g. `pyra5` to Abaqus without the
   right element name): fail, or skip with a warning?
3. Original ids (Gmsh node tags, Abaqus element numbers): keep as `point_data["id"]` /
   `cell_data["id"]` by default, so round trips keep numbering?

## Node ordering sources (to fill in with each reader)
- VTK: `vtkCellType.h` and the VTK file format docs (higher-order cells).
- Gmsh: "Node ordering" in the Gmsh reference manual.
- Abaqus: element library docs (C3D10, C3D20, C3D27 ...).
- MED: MED-fichier documentation (connectivity order per geometry type).

Each permutation gets a test against a file written by that format's own tool where we
can (gmsh, VTK), checked by element volume / face orientation, not by eye.

## Testing
- Round trips per format (write -> read -> equal mesh).
- Fixtures written by the reference tools (gmsh, VTK, Salome, Abaqus/CalculiX examples), small
  and committed, with their licence noted.
- CI on Linux for Python 3.11-3.14 and on Windows/macOS for one version.

## Plan
1. Core model and cell table (this commit).
2. Gmsh MSH 4.1 reader, then writer: pyfebio's and bkrsim's need.
3. VTU reader and writer.
4. Abaqus .inp.
5. MED.
6. pyfebio: replace `translate_meshio` with a `meshferry.Mesh` translator, drop meshio.
