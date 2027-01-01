"""Write MED files (HDF5, MED 4.0 layout, as MEDCoupling and gmsh read them).

- One MED cell type per meshferry type; blocks of the same type are stored together.
- `point_sets` become node groups, `cell_sets` cell groups (via MED families).
- ``point_data["id"]`` / ``cell_data["id"]`` become node / element numbers (decision 3;
  element numbers for the cell types that have any);
  other numeric point and cell data become fields (one value per node / per cell).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from os import PathLike

import h5py
import numpy as np
from numpy.typing import NDArray

from .._ids import cell_ids, point_ids
from ..mesh import Mesh
from ..node_order import reorder
from ._types import FLOAT64, GROUP, INT32, INT64, MED_TYPES, NAME, NO_PROFILE, NO_STEP, SHORT

#: MED 4.0: MED 4.1 adds per-field index attributes (LEN, LGC, ... as HDF5 bitfields)
#: that MED 4.1+ libraries expect in 4.1 files and crash without; 4.0 files have none.
VERSION = (4, 0, 0)


def _s(text: str, width: int | None = None) -> np.bytes_:
    raw = text.encode("latin-1")
    if width is not None:
        raw = raw.ljust(width)
    return np.bytes_(raw)


def _check_name(kind: str, name: str, limit: int) -> None:
    if len(name.encode("latin-1", errors="replace")) > limit:
        raise ValueError(f"MED: {kind} name {name!r} is longer than {limit} characters")


def _string_attr(obj: h5py.Group, key: str, value: np.bytes_) -> None:
    """A null-terminated fixed-length string attribute, as the MED library writes them."""
    raw = bytes(value) + b"\0"
    file_type = h5py.h5t.C_S1.copy()
    file_type.set_size(len(raw))
    file_type.set_strpad(h5py.h5t.STR_NULLTERM)
    attr = h5py.h5a.create(obj.id, key.encode(), file_type, h5py.h5s.create(h5py.h5s.SCALAR))
    attr.write(np.array(raw, dtype=f"S{len(raw)}"), mtype=file_type)


def _group(parent: h5py.Group, name: str, **attrs: object) -> h5py.Group:
    g = parent.create_group(name, track_order=True)
    for k, v in attrs.items():
        if isinstance(v, np.bytes_):
            _string_attr(g, k, v)
        else:
            g.attrs[k] = v
    return g


def _data(parent: h5py.Group, name: str, values: NDArray, count: int) -> None:
    d = parent.create_dataset(name, data=values)
    d.attrs["CGT"] = np.int64(1)
    d.attrs["NBR"] = np.int64(count)


def _families(
    kind: str, rows: int, sets: Mapping[str, NDArray[np.int64]], sign: int
) -> tuple[NDArray[np.int64], dict[int, tuple[str, ...]]]:
    """Family of each entity (0: no group; numbered `sign` * 1, 2, ...) and each family's groups."""
    names = sorted(sets)
    for name in names:
        _check_name(f"{kind} group", name, GROUP)
    if not names:
        return np.zeros(rows, np.int64), {}
    member = np.zeros((rows, len(names)), dtype=bool)
    for j, name in enumerate(names):
        member[np.asarray(sets[name], dtype=np.int64), j] = True
    combos, inverse = np.unique(member, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    fam = np.zeros(rows, np.int64)
    groups: dict[int, tuple[str, ...]] = {}
    number = 0
    for c, combo in enumerate(combos):
        if not combo.any():
            continue
        number += 1
        fam[inverse == c] = sign * number
        groups[sign * number] = tuple(names[j] for j in np.flatnonzero(combo))
    return fam, groups


def _write_families(fas: h5py.Group, kind: str, groups: dict[int, tuple[str, ...]]) -> None:
    if not groups:
        return
    parent = _group(fas, kind)
    for number, names in sorted(groups.items(), key=lambda item: abs(item[0])):
        fam = _group(parent, f"FAM_{number}", NUM=np.int64(number))
        gro = _group(fam, "GRO", NBR=np.int64(len(names)))
        # One element of 80 characters (an HDF5 array type) per group, space padded.
        rows = np.full((len(names), GROUP), ord(" "), dtype=np.int8)
        for i, name in enumerate(names):
            raw = np.frombuffer(name.encode("latin-1"), dtype=np.uint8)
            rows[i, : len(raw)] = raw.astype(np.int8)
        nom = gro.create_dataset("NOM", shape=(len(names),), dtype=np.dtype((np.int8, (GROUP,))))
        nom[...] = rows


def _field_values(name: str, values: NDArray) -> tuple[NDArray, int, int] | None:
    """(values as (rows, components), components, MED type) or None if not storable."""
    a = np.asarray(values)
    if a.dtype == bool:
        a = a.astype(np.int32)
    if np.issubdtype(a.dtype, np.floating):
        a, typ = a.astype(np.float64), FLOAT64
    elif np.issubdtype(a.dtype, np.integer):
        small = a.size == 0 or (np.sort(a, axis=None)[0] >= -(2**31) and np.sort(a, axis=None)[-1] < 2**31)
        a, typ = (a.astype(np.int32), INT32) if small else (a.astype(np.int64), INT64)
    else:
        warnings.warn(f"MED: not writing data {name!r} of type {a.dtype}", stacklevel=4)
        return None
    a = a.reshape(len(a), -1)
    return a, a.shape[1], typ


def _field(cha: h5py.Group, name: str, mesh: str, components: int, typ: int) -> h5py.Group:
    _check_name("field", name, NAME)
    field = _group(
        cha,
        name,
        MAI=_s(mesh),
        NCO=np.int64(components),
        NOM=_s("", SHORT * components),
        TYP=np.int64(typ),
        UNI=_s("", SHORT * components),
        UNT=_s(""),
    )
    return _group(
        field, NO_STEP, NDT=np.int64(-1), NOR=np.int64(-1), PDT=np.float64(0.0), RDT=np.int64(-1), ROR=np.int64(-1)
    )


def _field_values_at(step: h5py.Group, support: str, values: NDArray) -> None:
    g = _group(step, support, GAU=_s(""), PFL=_s(NO_PROFILE))
    inner = _group(g, NO_PROFILE, GAU=_s(""), NBR=np.int64(len(values)), NGA=np.int64(1))
    inner.create_dataset("CO", data=np.ascontiguousarray(values.T).ravel())


def write(path: str | PathLike[str], mesh: Mesh, *, name: str = "mesh", keep_ids: bool = True) -> None:
    """Write `mesh` as MED mesh `name`."""
    _check_name("mesh", name, NAME)
    n, space = mesh.points.shape
    by_type: dict[str, list[int]] = {}
    for i, b in enumerate(mesh.blocks):
        by_type.setdefault(b.type, []).append(i)

    # Families: every cell of every type shares one numbering of cell families.
    offsets = np.cumsum([0] + [len(b) for b in mesh.blocks])
    all_sets = {
        set_name: np.concatenate([offsets[b] + np.asarray(ids, dtype=np.int64) for b, ids in members.items()] or [[]])
        for set_name, members in mesh.cell_sets.items()
    }
    cell_fam, cell_groups = _families("cell", int(offsets[-1]), all_sets, -1)
    node_fam, node_groups = _families("node", n, mesh.point_sets, 1)

    write_point_ids = keep_ids and "id" in mesh.point_data
    cell_numbers, _ = cell_ids(mesh, keep_ids)

    with h5py.File(path, "w", track_order=True) as f:
        info = _group(f, "INFOS_GENERALES")
        for key, v in zip(("MAJ", "MIN", "REL"), VERSION, strict=True):
            info.attrs[key] = np.int64(v)
        dim = max((b.dimension for b in mesh.blocks), default=space)
        m = _group(
            _group(f, "ENS_MAA"),
            name,
            DES=_s("written by meshferry"),
            DIM=np.int64(dim),
            ESP=np.int64(space),
            NOM=_s("", SHORT * space),
            NXI=np.int64(-1),
            NXT=np.int64(-1),
            REP=np.int64(0),
            SRT=np.int64(0),
            TYP=np.int64(0),
            UNI=_s("", SHORT * space),
            UNT=_s(""),
            UNV=_s(""),
        )
        step = _group(
            m,
            NO_STEP,
            CGT=np.int64(1),
            NDT=np.int64(-1),
            NOR=np.int64(-1),
            NXI=np.int64(-1),
            NXT=np.int64(-1),
            PDT=np.float64(0.0),
            PVI=np.int64(-1),
            PVT=np.int64(-1),
        )
        noe = _group(step, "NOE", CGS=np.int64(1), CGT=np.int64(1), PFL=_s(NO_PROFILE))
        _data(noe, "COO", np.ascontiguousarray(mesh.points.T).ravel(), n)
        _data(noe, "FAM", node_fam, n)
        if write_point_ids:
            _data(noe, "NUM", point_ids(mesh, True), n)

        mai = _group(step, "MAI", CGT=np.int64(1))
        for type_name, indices in by_type.items():
            med, geo = MED_TYPES[type_name]
            cells = np.concatenate([reorder(mesh.blocks[i].cells, type_name, "febio", "med") for i in indices])
            count = len(cells)
            g = _group(mai, med, CGS=np.int64(1), CGT=np.int64(1), GEO=np.int64(geo), PFL=_s(NO_PROFILE))
            _data(g, "NOD", np.ascontiguousarray(cells.T).ravel() + 1, count)
            _data(g, "FAM", np.concatenate([cell_fam[offsets[i] : offsets[i + 1]] for i in indices]), count)
            if keep_ids and any("id" in mesh.blocks[i].cell_data for i in indices):
                _data(g, "NUM", np.concatenate([cell_numbers[i] for i in indices]), count)

        fas = _group(_group(f, "FAS"), name)
        _group(fas, "FAMILLE_ZERO", NUM=np.int64(0))
        _write_families(fas, "NOEUD", node_groups)
        _write_families(fas, "ELEME", cell_groups)

        _write_fields(f, mesh, name, by_type)


def _write_fields(f: h5py.File, mesh: Mesh, name: str, by_type: dict[str, list[int]]) -> None:
    fields: dict[str, tuple[str, list[tuple[str, NDArray]]]] = {}  # name -> (support, [(MED support, values)])
    for key, values in mesh.point_data.items():
        if key != "id":
            fields[key] = ("points", [("NOE", values)])
    cell_keys = sorted({k for b in mesh.blocks for k in b.cell_data if k != "id"})
    for key in cell_keys:
        if key in fields:
            warnings.warn(f"MED: {key!r} is both point and cell data; writing the point data only", stacklevel=3)
            continue
        parts = []
        for type_name, indices in by_type.items():
            blocks = [mesh.blocks[i] for i in indices]
            if all(key in b.cell_data for b in blocks):
                parts.append(
                    (f"MAI.{MED_TYPES[type_name][0]}", np.concatenate([np.asarray(b.cell_data[key]) for b in blocks]))
                )
            elif any(key in b.cell_data for b in blocks):
                warnings.warn(
                    f"MED: cell data {key!r} is on some {type_name} blocks only; not writing it there", stacklevel=3
                )
        fields[key] = ("cells", parts)
    if not any(parts for _, parts in fields.values()):
        return
    cha = _group(f, "CHA")
    for key, (_, parts) in fields.items():
        converted = [(s, _field_values(key, v)) for s, v in parts]
        converted = [(s, c) for s, c in converted if c is not None]
        if not converted:
            continue
        shapes = {(c[1], c[2]) for _, c in converted}
        if len(shapes) > 1:
            warnings.warn(
                f"MED: cell data {key!r} differs in shape or type between cell types; not writing it", stacklevel=3
            )
            continue
        components, typ = shapes.pop()
        step = _field(cha, key, name, components, typ)
        for support, (values, _, _) in converted:
            _field_values_at(step, support, values)
