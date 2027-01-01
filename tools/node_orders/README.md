# Node order tables

`src/meshferry/node_order.py` stores each format's reference node positions per cell type.
They are derived from each format's own code, not typed in from manuals:

1. `python febio_harness.py <FEBio checkout> > febio_nodes.txt`: compiles FEBio's
   `shape_fnc` code (FECore/FESolidElementShape.cpp, FESurfaceElementShape.cpp; edges
   from `FELine2_`/`FEBeam3_::shape` in FEElementTraits.cpp) and finds
   where each node's shape function is 1 and the others 0.
2. `python derive.py` (needs `vtk`, `gmsh`, `meshio`): does the same with
   `vtkCell.InterpolateFunctions`, reads Gmsh's local node coordinates
   (`gmsh.model.mesh.getElementProperties`), and writes `derived.json`. It also checks
   the Gmsh -> VTK permutations against meshio's.
3. `python derive_abaqus.py <CalculiX src>` (needs gmsh, meshferry; CalculiX source from
   dhondt.de, e.g. ccx_2.23.src.tar.bz2, about 1.5 MB): reads which Gmsh node gmsh's Abaqus
   writer puts in each Abaqus slot, checks the result against CalculiX's face tables
   (addimdnodedload.f: ifaceq, ifacet, ifacew) and C3D27 against the Abaqus manual, and
   writes `derived_abaqus.json`.
4. `python derive_med.py` (needs gmsh, h5py, medcoupling): places one element of each type
   at Gmsh's reference positions, writes it with gmsh's MED writer, reads which Gmsh node
   lands in each MED slot, checks every cell with MEDCoupling (positive volume, not
   flagged as badly oriented, midside nodes at edge midpoints), and writes
   `derived_med.json`.
5. `python make_table.py`: prints the `_NODES` tables for `node_order.py`.

Last run 2026-12-31 (edges added the same day): FEBio master, VTK 9.7.2, gmsh 4.15,
meshio 5.3.5 (edges: gmsh 5.0.0). Result: VTK and FEBio
differ only in hex27's four side-face centre nodes; Gmsh differs from VTK in tet10, penta15,
hex20 and hex27. Abaqus (derive_abaqus.py, CalculiX 2.23, gmsh 5.0.0): differs from FEBio
only in line3 (midpoint second) and hex27 (centroid 21, face centres 22-27); no problems
against CalculiX's faces; no C3D5 from any tool here, so no pyramid order. MED
(derive_med.py, gmsh 5.0.0, MEDCoupling 9.15.0): every 3D cell has its bottom face
numbered the other way round from FEBio (edges and faces follow); lines and 2D cells match;
no problems in MEDCoupling's checks.

pyfebio's `translate_meshio` hex27 permutation gives valid FEBio elements, but each one
rotated (the derived order followed by a proper rotation of the reference cube), so element
local axes differ from the source mesh.
