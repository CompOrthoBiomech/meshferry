# CLAUDE.md - agent guide for meshferry

Slim, typed mesh file translation (Gmsh MSH 4.1, VTU/VTP, Abaqus .inp, MED; STL, PLY,
OBJ for surfaces) replacing meshio for our projects (pyfebio first) and the FEBio
community. Read `docs/design.md` before changing the model or adding a format.

## Invariants
- Dependencies: numpy and h5py only. No VTK, gmsh, meshio or pyvista at runtime; they
  may be used to make test fixtures.
- Inside meshferry, connectivity is 0-based and in **FEBio node order**; cell types use the
  FEBio-style names in `meshferry/cells.py`. Every reader permutes into that, every writer
  out of it, with `meshferry.node_order`. Its position tables are derived, not typed in
  (tools/node_orders/); a new format gets a table there plus a check against files that
  format's own tool wrote.
- `Mesh`/`CellBlock` are frozen and validated on construction; readers build them, never
  mutate them.
- Decode each binary array to its own length (never "from offset to end of file").
- Code is written fresh, not copied from meshio (MIT); reading it for format details is fine.

## Conventions
- Python >= 3.11 (pyfebio's floor), `uv` + `uv_build`, ruff (line length 120), pytest, ty.
- One subpackage per format: `meshferry/<format>/` with `read`/`write`; fixtures in
  `tests/data/<format>/`, small, with their source and licence noted.

## Commands
- `uv sync` - install
- `uv run pytest`
- `uv run ruff check . && uv run ruff format .`
- `uv run ty check`
- `uv sync --group docs && uv run sphinx-build -W -b html docs docs/_build/html` - docs
- Release: a GitHub release tagged `v<version>` (= `pyproject.toml` version) runs
  `.github/workflows/release.yml`: test -> docs to gh-pages -> PyPI (trusted publishing)
