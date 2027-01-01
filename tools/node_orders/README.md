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
3. `python make_table.py`: prints the `_NODES` tables for `node_order.py`.

Last run 2026-12-31 (edges added the same day): FEBio master, VTK 9.7.2, gmsh 4.15,
meshio 5.3.5 (edges: gmsh 5.0.0). Result: VTK and FEBio
differ only in hex27's four side-face centre nodes; Gmsh differs from VTK in tet10, penta15,
hex20 and hex27.

pyfebio's `translate_meshio` hex27 permutation gives valid FEBio elements, but each one
rotated (the derived order followed by a proper rotation of the reference cube), so element
local axes differ from the source mesh.
