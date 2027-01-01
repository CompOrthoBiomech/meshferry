"""Read MED files (HDF5, as written by Salome/MEDCoupling, gmsh, Code_Aster).

- Points: ``NOE/COO``; node numbers (``NOE/NUM``) become ``point_data["id"]``.
- One block per MED cell type, highest dimension first; element numbers (``NUM``)
  become ``cell_data["id"]``.
- Groups: MED stores each entity's family; a family lists the groups it belongs to.
  Node groups become `point_sets`, cell groups (on cells of any dimension) `cell_sets`.
- Fields (``CHA``) on this mesh with one value per node or per cell become point or
  cell data (the last time step if there are several). Fields on Gauss points, with a
  profile, or per element node are skipped with a warning.
"""

from __future__ import annotations

import warnings
from os import PathLike

import h5py
import numpy as np
from numpy.typing import NDArray

from ..cells import cell_type
from ..mesh import CellBlock, Mesh
from ..node_order import reorder
from ._types import BY_MED, NO_PROFILE, UNSUPPORTED


def _text(value: object) -> str:
    if isinstance(value, bytes | np.bytes_):
        return value.decode("latin-1").rstrip(" \0")
    return str(value).rstrip(" \0")


def _names(rows: NDArray) -> list[str]:
    """Group names: an (n, 80) array of character codes, space or null padded."""
    rows = np.atleast_2d(np.asarray(rows))
    if rows.dtype.kind in "SU":
        return [_text(r) for r in rows.ravel()]
    return [bytes(r.astype(np.uint8)).decode("latin-1").rstrip(" \0") for r in rows]


def _step(group: h5py.Group) -> h5py.Group:
    """The last time step of a mesh or field (by time, then iteration)."""
    steps = [g for g in group.values() if isinstance(g, h5py.Group)]
    if not steps:
        raise ValueError(f"MED: {group.name} has no step")

    def key(g: h5py.Group) -> tuple[int, int]:
        return int(g.attrs.get("NDT", -1)), int(g.attrs.get("NOR", -1))

    return max(steps, key=key)


def _dataset(group: h5py.Group, name: str, count: int, width: int = 1) -> NDArray | None:
    """Dataset `name` as (count,) or (count, width) values; None if absent.

    Multi-column arrays are stored column by column ("no interlace": all x, then all y),
    except in MED >= 5 files whose dataset has ``ILC`` = 0 (row by row, as gmsh writes
    them); gmsh's MED library reads ILC 1 as column by column too.
    """
    if name not in group:
        return None
    ds = group[name]
    data = np.asarray(ds[()])
    if data.size != count * width:
        raise ValueError(f"MED: {group.name}/{name} has {data.size} values, expected {count} x {width}")
    if width == 1:
        return data.ravel()
    interlace = int(ds.attrs.get("ILC", 1))
    if interlace == 0:
        return data.reshape(count, width)
    if interlace == 1:
        return data.reshape(width, count).T
    raise ValueError(f"MED: {group.name}/{name} has interlace mode ILC={interlace}; expected 0 or 1")


def _families(fas: h5py.Group | None) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """(node families, cell families): family number -> group names."""
    nodes: dict[int, list[str]] = {}
    cells: dict[int, list[str]] = {}
    if fas is None:
        return nodes, cells
    for kind, out in (("NOEUD", nodes), ("ELEME", cells)):
        if kind not in fas:
            continue
        for fam in fas[kind].values():
            groups = _names(fam["GRO/NOM"][()]) if "GRO" in fam and "NOM" in fam["GRO"] else []
            out[int(fam.attrs["NUM"])] = [g for g in groups if g]
    return nodes, cells


def _members(families: NDArray, groups_of: dict[int, list[str]]) -> dict[str, NDArray[np.int64]]:
    """Group name -> sorted indices of the entities whose family is in that group."""
    out: dict[str, list[NDArray[np.int64]]] = {}
    for fam in np.unique(families):
        for name in groups_of.get(int(fam), []):
            out.setdefault(name, []).append(np.flatnonzero(families == fam))
    return {name: np.sort(np.concatenate(parts)) for name, parts in out.items()}


def read(path: str | PathLike[str], mesh: str | None = None) -> Mesh:
    """Read mesh `mesh` (default: the file's only mesh) of a MED file."""
    with h5py.File(path, "r") as f:
        if "ENS_MAA" not in f or not len(f["ENS_MAA"]):
            raise ValueError(f"{path}: no MED mesh (no /ENS_MAA)")
        names = list(f["ENS_MAA"])
        if mesh is None:
            if len(names) > 1:
                raise ValueError(f"{path}: several meshes ({', '.join(names)}); pass mesh=")
            mesh = names[0]
        elif mesh not in names:
            raise KeyError(f"{path}: no mesh {mesh!r}; meshes: {', '.join(names)}")
        group = f["ENS_MAA"][mesh]
        if int(group.attrs.get("TYP", 0)) != 0:
            raise ValueError(f"{path}: mesh {mesh!r} is structured; only unstructured MED meshes are supported")
        space = int(group.attrs["ESP"])
        step = _step(group)

        noe = step["NOE"]
        n = int(noe["COO"].attrs["NBR"])
        coords = _dataset(noe, "COO", n, space)
        assert coords is not None
        points = coords.reshape(n, space).astype(np.float64)
        if space == 1:
            points = np.column_stack([points, np.zeros(n)])
        point_data: dict[str, NDArray] = {}
        node_numbers = _dataset(noe, "NUM", n)
        if node_numbers is not None:
            point_data["id"] = node_numbers.astype(np.int64)
        node_fam = _dataset(noe, "FAM", n)

        node_groups, cell_groups = _families(f["FAS"].get(mesh) if "FAS" in f else None)

        raw: list[tuple[str, str, NDArray[np.int64], NDArray | None, NDArray | None]] = []
        for med, cg in step["MAI"].items() if "MAI" in step else []:
            if med not in BY_MED:
                what = UNSUPPORTED.get(med, "unknown")
                raise ValueError(f"{path}: MED cell type {med} ({what}) has no meshferry cell type")
            name = BY_MED[med]
            k = cell_type(name).nodes
            count = int(cg["NOD"].attrs["NBR"])
            nod = _dataset(cg, "NOD", count, k)
            assert nod is not None
            cells = nod.reshape(count, k).astype(np.int64) - 1
            raw.append((med, name, reorder(cells, name, "med"), _dataset(cg, "NUM", count), _dataset(cg, "FAM", count)))
        raw.sort(key=lambda r: (-cell_type(r[1]).dimension, list(BY_MED).index(r[0])))

        blocks_data: list[dict[str, NDArray]] = [{} for _ in raw]
        for i, (_, _, _, num, _) in enumerate(raw):
            if num is not None:
                blocks_data[i]["id"] = num.astype(np.int64)
        _fields(f, mesh, n, raw, point_data, blocks_data)

        point_sets = _members(node_fam, node_groups) if node_fam is not None else {}
        cell_sets: dict[str, dict[int, NDArray[np.int64]]] = {}
        for i, (*_, fam) in enumerate(raw):
            if fam is None:
                continue
            for name, ids in _members(fam, cell_groups).items():
                cell_sets.setdefault(name, {})[i] = ids

    blocks = [
        CellBlock(name, cells, cell_data=data) for (_, name, cells, _, _), data in zip(raw, blocks_data, strict=True)
    ]
    return Mesh(points, blocks, point_data=point_data, point_sets=point_sets, cell_sets=cell_sets)


def _values(group: h5py.Group, rows: int, components: int, where: str) -> NDArray | None:
    """A field's values on one support: (rows,) or (rows, components); None if not plain."""
    if NO_PROFILE not in group:
        warnings.warn(f"MED: skipping {where}: stored with a profile (on part of the entities)", stacklevel=4)
        return None
    values = group[NO_PROFILE]
    if int(values.attrs.get("NGA", 1)) != 1:
        warnings.warn(f"MED: skipping {where}: {int(values.attrs['NGA'])} values per cell", stacklevel=4)
        return None
    data = _dataset(values, "CO", rows, components)
    assert data is not None
    data = data.reshape(rows, components)
    return data[:, 0] if components == 1 else data


def _fields(
    f: h5py.File,
    mesh: str,
    n: int,
    raw: list[tuple[str, str, NDArray[np.int64], NDArray | None, NDArray | None]],
    point_data: dict[str, NDArray],
    blocks_data: list[dict[str, NDArray]],
) -> None:
    if "CHA" not in f:
        return
    block_of = {med: i for i, (med, *_) in enumerate(raw)}
    for name, field in f["CHA"].items():
        if _text(field.attrs.get("MAI", b"")) != mesh:
            continue
        components = int(field.attrs["NCO"])
        step = _step(field)
        for support, group in step.items():
            where = f"field {name!r} on {support}"
            if support == "NOE":
                values = _values(group, n, components, where)
                if values is not None:
                    point_data[name] = values
            elif support.startswith("MAI.") and support[4:] in block_of:
                i = block_of[support[4:]]
                values = _values(group, len(raw[i][2]), components, where)
                if values is not None:
                    blocks_data[i][name] = values
            else:
                warnings.warn(f"MED: skipping {where} (not per node or per cell)", stacklevel=3)
