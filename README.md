# meshferry

[![Test](https://github.com/CompOrthoBiomech/meshferry/actions/workflows/test.yml/badge.svg)](https://github.com/CompOrthoBiomech/meshferry/actions/workflows/test.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://comporthobiomech.github.io/meshferry/coverage.json)](https://github.com/CompOrthoBiomech/meshferry/actions/workflows/release.yml)
[![PyPI](https://img.shields.io/pypi/v/meshferry)](https://pypi.org/project/meshferry/)
[![Docs](https://img.shields.io/badge/docs-latest-blue)](https://comporthobiomech.github.io/meshferry/)

Slim, typed mesh file translation for finite element work, made for the FEBio community.
Documentation: <https://comporthobiomech.github.io/meshferry/>.

Status: **pre-alpha**. The mesh model and Gmsh MSH 4.1, VTU, Abaqus .inp, MED and the
surface formats (VTP, STL, PLY, OBJ) are in place (see [docs/design.md](docs/design.md)).

| Format | Status |
|---|---|
| Gmsh MSH 4.1 | read and write (ASCII and binary) |
| VTU / VTK XML | read and write (ASCII, inline and appended binary; zlib, lzma) |
| Abaqus .inp | read and write (nodes, elements, sets, surfaces; parts and instances flattened) |
| MED (Salome, code_aster) | read and write (node and cell groups, numbers, per-node and per-cell fields) |
| VTP / VTK XML PolyData | read and write (surfaces, lines, vertices) |
| STL | read and write (ASCII and binary; named solids as sets) |
| PLY | read and write (ASCII and binary; triangles and quads, vertex and face properties) |
| OBJ | read and write (faces, lines, points; groups as sets) |

Why another mesh library? meshio is no longer maintained, its VTU reader fails on Python
3.13.13 and later, and its API is awkward for FE work. meshferry keeps meshio's virtue of
few dependencies (numpy, h5py) and gives you:

- one `Mesh` object: points, cell blocks, point/cell data, named point and cell sets;
- FEBio-style cell type names (`tet10`, `hex20`, `tri3`, ...);
- 0-based connectivity in FEBio node order, whatever the file format, so meshes go
  straight into FEBio (pyfebio) without reordering.

```python
import numpy as np
import meshferry as mf

mesh = mf.Mesh(
    points=np.random.rand(8, 3),
    blocks=[mf.CellBlock("hex8", np.arange(8).reshape(1, 8))],
    cell_sets={"all": {0: np.array([0])}},
)
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
uv run ty check
uv sync --group docs && uv run sphinx-build -W -b html docs docs/_build/html   # docs
```

Releases: publishing a GitHub release tagged `v<version>` (matching `pyproject.toml`)
runs `.github/workflows/release.yml`: tests, then the docs to GitHub Pages, then the
package to PyPI (trusted publishing).

## License
Apache-2.0
