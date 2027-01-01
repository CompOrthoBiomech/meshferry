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
| VTU (VTK XML unstructured grid) | yes | yes | ASCII, inline and appended; raw or base64; zlib or lzma (LZ4 refused); UInt32/UInt64 headers; either byte order; several pieces. Each array decoded to its own length. Cells grouped by type (file order kept within a type); sets as UInt8 `set:<name>` arrays |
| Legacy VTK (.vtk 4.2/5.1) | later | later | |
| Abaqus .inp | yes | yes | the mesh subset: `*NODE`, `*ELEMENT`, `*NSET`, `*ELSET` (incl. `GENERATE`), element-based `*SURFACE`, `*INCLUDE`, Part/Assembly/Instance flattened |
| MED (Salome, code_aster; HDF5) | yes | yes | MED 3.x/4.x; families -> named point/cell groups |

Not in scope: XDMF / time series, solver input decks beyond the mesh (FEBio `.feb` is pyfebio's job).

## The mesh object (`meshferry.Mesh`)
- `points`: (n, 2 or 3) float64.
- `blocks`: list of `CellBlock(type, cells, cell_data, label)`, in file order. `type` is a FEBio-style
  name (`tet4`, `hex20`, `tri3`, ...; `meshferry.cells`). `cells` is (n, nodes) int64,
  **0-based, FEBio node order**. Readers permute their format's order into it; writers back.
- `label` (optional): the source format's own name for the block's cells where `type` is
  ambiguous, e.g. Abaqus `C3D8R` vs `C3D8` (both hex8). Writers of that format use it
  when it is valid for `type` (an explicit writer option still wins); others ignore it.
- `point_data`: name -> (n, ...) array. Cell data lives on its block.
- `point_sets`: name -> point indices. `cell_sets`: name -> {block index: cell indices}.
- Frozen dataclasses, validated on construction (shapes, index ranges, row counts).

Why these choices:
- **FEBio node order and FEBio names** are what our users put in models: meshferry output
  goes into FEBio (pyfebio) with no renaming and no reordering downstream.
- **Sets keyed by block** keep a set that spans types (a Gmsh physical group of tets and
  prisms) without copying connectivity.

## Node order
`meshferry.node_order` stores each format's reference node positions per cell type and
computes permutations from them (`permutation(type, source, target)`, `reorder(...)`). The
positions are derived from each format's own code, not typed in from manuals
(tools/node_orders/): FEBio's `shape_fnc` code compiled and evaluated, VTK's
`InterpolateFunctions`, Gmsh's `getElementProperties`; Abaqus from gmsh's Abaqus writer,
checked against CalculiX's face tables (Abaqus itself cannot be run here). Findings
(2026-12-31):

| Cell type | VTK vs FEBio | Gmsh vs FEBio | Abaqus vs FEBio |
|---|---|---|---|
| hex27 | side-face centres: FEBio 20-23 = VTK 22, 21, 23, 20 | differs (edges and faces) | node 21 is the centroid, 22-27 face centres S1..S6 |
| hex20, tet10, penta15 | same | differs | same |
| line3 | same | same | midpoint is node 2 (T3D3, B32) |
| pyra5 | same | same | none: no tool writes C3D5 to derive it from, so refused |
| all others (line2, tri3/6, quad4/8/9, tet4, penta6, hex8) | same | same | same |

- The Gmsh -> VTK permutations agree with meshio 5.3.5's for every type (an independent check).
- pyfebio's `translate_meshio` hex27 permutation gives valid elements, but each rotated
  (the derived order followed by a proper rotation of the reference cube), so element local
  axes differ from the source mesh. pyfebio should take meshferry's order as is.
- Abaqus: CalculiX's face lists (S1..S6, outward, midside nodes included) all sit on the
  derived positions; C3D27 agrees with the Abaqus manual (2016, 28.1.4: node 21 centroid,
  22-27 on faces 1-6). The same CalculiX corner lists define faces for `*SURFACE`.
- Still to add, with its reader: MED order, checked by element volume and face orientation
  on files Salome wrote.

## Decisions
1. **Element-based surfaces** (Abaqus `*SURFACE`, element + face id) become explicit face
   blocks (tri/quad cells, as a named cell set) at read time; the element link is dropped.
   An .inp -> .inp round trip recovers it on write by looking each face up among the solid
   elements' faces (sorted corner nodes -> element, local face): linear time, exact for
   boundary faces. An interior face belongs to two elements; the writer picks the one the
   face's orientation points out of. As built: only face cells in a set become surfaces
   (and are then not written as elements); face cells in no set stay elements. Abaqus
   faces are outward, so an inward-oriented face comes back outward. Shell surfaces
   (SPOS/SNEG) work the same way; edge surfaces of 2D elements are not supported yet.
2. **A cell type the target format can't hold**: writing fails with an error naming the type
   and the format. Skipping would silently change the mesh.
3. **Original ids** (Gmsh node tags, Abaqus node and element numbers, MED numbers) are kept
   by default as `point_data["id"]` and `cell_data["id"]`, so round trips keep numbering.
   Writers use them when present and unique, else number from 1. As built
   (`meshferry._ids`): cells without an id (no array, or id <= 0) are numbered after the
   largest id; repeated ids (e.g. Abaqus instances of one part) mean numbering from 1,
   with a warning. VTU cell data present on some blocks only is filled (NaN, -1 or 0).

## Testing
- Round trips per format (write -> read -> equal mesh).
- Fixtures written by the reference tools (gmsh, VTK, Salome, Abaqus/CalculiX examples), small
  and committed, with their licence noted.
- CI on Linux for Python 3.11-3.14 and on Windows/macOS for one version.

## Plan
1. Core model, cell table, node order tables.
2. Gmsh MSH 4.1 reader and writer (done): pyfebio's and bkrsim's need. The reader makes
   one block per element type (cell data `id` = element tag, `gmsh:entity`), keeps node
   tags as point data `id`, turns physical groups into cell sets (and dimension-0 groups
   into point sets too), and refuses partitioned files and other MSH versions. Fixtures
   come from gmsh 5.0.0 (tests/data/gmsh/make_fixtures.py); the tests check every node
   against its FEBio reference position interpolated from the element's corners.
   The writer makes Gmsh entities from the sets (elements of one dimension with the same
   original entity and the same cell sets share one), keeps ids by default, writes point
   sets as vertex elements, and keeps point and cell order (runs of node and element
   blocks; gmsh accepts several per entity). Written files read back identically, and
   tools/check_gmsh_writer.py checks that gmsh itself sees the same nodes, elements (in
   Gmsh node order) and physical groups.
3. VTU reader and writer (done). Fixtures: one mesh of every cell type built by VTK 9.7.2
   itself (vtkCellTypeSource), written in each of VTK's layouts (tests/data/vtu/
   make_fixtures.py); the tests compare with VTK's reader and check node positions.
   tools/check_vtu_writer.py checks VTK reads meshferry's files as meant, in every
   encoding. VTU has no sets: the writer stores them as UInt8 arrays `set:<name>`, which
   the reader turns back into sets (and ParaView can threshold).
4. Abaqus .inp (done). Reader: keywords case-insensitive, `*INCLUDE`, parts flattened
   (instance translation then rotation; with several instances, part sets are named
   `<instance>.<set>`), sets by label, name or `GENERATE`, `INTERNAL` sets usable but not
   returned, element `*SURFACE` -> outward face cells (a face in several surfaces is one
   cell), node `*SURFACE` -> point set, other surface types skipped with a warning. One
   block per Abaqus type (C3D8 and C3D8R stay apart), the name kept as the block's
   `label`; the writer uses `element_types=`, then the label, then `abaqus.DEFAULT_NAMES`. Fixtures: gmsh-written
   .inp (checked against gmsh's API) and a hand-written file in Abaqus/CAE's layout.
   tools/check_abaqus_writer.py reads meshferry's files with meshio (all it can read
   agree; meshio 5.3.5 cannot read C3D27 or C3D15).
5. MED.
6. pyfebio: replace `translate_meshio` with a `meshferry.Mesh` translator, drop meshio.
