# SPDX-License-Identifier: GPL-3.0-or-later
"""Read CSV, CSV.GZ, ECSV, VOTable and FITS binary tables.

Only mapped columns are parsed. Files are recognised by content, not by name:
the bulk Gaia "*.csv.gz" files, for example, are really ECSV.
"""

import gzip
import io
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import AlmagestError, Cancelled
from .columns import ROLES, TEXT_ROLES

BLOCK = 16 * 1024 * 1024
_NULLS = ("", "null", "NULL", "nan", "NaN", "--")


@dataclass
class FileInfo:
    path: str
    kind: str                                   # CSV, ECSV, VOTABLE, FITS
    names: list
    units: dict = field(default_factory=dict)   # name: unit string
    ref_epoch: float = None                     # first row, only for release detection
    notes: list = field(default_factory=list)


def _nothing(*_args):
    return None


def _is_gzip(path):
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def _open(path):
    """Return ``(stream, raw)``; raw.tell() gives progress in file bytes."""
    raw = open(path, "rb")
    return (gzip.GzipFile(fileobj=raw) if _is_gzip(path) else raw), raw


def _sniff(path):
    stream, raw = _open(path)
    with raw, stream:
        head = stream.read(4096)
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if head.startswith(b"SIMPLE  ="):
        return "FITS"
    if text.startswith(b"# %ECSV"):
        return "ECSV"
    if text.startswith(b"<") and (b"VOTABLE" in head.upper() or text.startswith(b"<?xml")):
        return "VOTABLE"
    if not text:
        raise AlmagestError("The file is empty.")
    if b"\x00" in head or text.startswith(b"<"):
        raise AlmagestError("Not a CSV, ECSV, VOTable or FITS table.")
    return "CSV"


def _split_header(line, delimiter):
    import csv
    return [n.strip() for n in next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))]


def _text_header(stream, kind):
    """Read up to and including the column line. Return names, units, delimiter."""
    comments = []
    while True:
        raw = stream.readline()
        if not raw:
            raise AlmagestError("The file has no column names.")
        line = raw.decode("utf-8-sig").rstrip("\r\n")
        if line.startswith("#"):
            comments.append(line)
        elif line.strip():
            break
    units, delimiter = {}, ","
    if kind == "ECSV":
        import yaml
        head = yaml.load("\n".join(c[2:] for c in comments if not c.startswith("# %")), _loader())
        delimiter = head.get("delimiter", " ")
        units = {c["name"]: str(c["unit"]) for c in head["datatype"] if c.get("unit") is not None}
    names = _split_header(line, delimiter)
    return names, units, delimiter


def _loader():
    """A safe YAML loader that reads astropy's custom tags (units, mixins) as plain text."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def plain(loader, _suffix, node):
        if isinstance(node, yaml.MappingNode):
            value = loader.construct_mapping(node, deep=True)
            return value.get("unit", value)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("!", plain)
    return Loader


def _check_names(names):
    seen, twice = set(), set()
    for n in names:
        (twice if n in seen else seen).add(n)
    if twice:
        raise AlmagestError("Duplicate column name(s): " + ", ".join(sorted(twice)) + ".")
    if "" in seen:
        raise AlmagestError("The header has a column without a name.")


def _fits_tables(hdul):
    from astropy.io import fits
    return [i for i, h in enumerate(hdul) if isinstance(h, (fits.BinTableHDU, fits.TableHDU))
            and not isinstance(h, fits.CompImageHDU)]


def _votable(path, **kwargs):
    from astropy.io.votable import parse
    from astropy.io.votable.exceptions import VOWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VOWarning)
        stream, raw = _open(path)
        with raw, stream:
            return parse(stream, **kwargs)


def inspect(path):
    """Read the header only and return a FileInfo."""
    if not os.path.isfile(path):
        raise AlmagestError(f"File not found: {path}")
    kind = _sniff(path)
    info = FileInfo(path, kind, [])
    if kind in ("CSV", "ECSV"):
        stream, raw = _open(path)
        with raw, stream:
            info.names, info.units, delimiter = _text_header(stream, kind)
            first = stream.readline().decode("utf-8").rstrip("\r\n")
        lower = [n.lower() for n in info.names]
        if first and "ref_epoch" in lower:
            info.ref_epoch = _maybe_float(_split_header(first, delimiter), lower.index("ref_epoch"))
    elif kind == "FITS":
        from astropy.io import fits
        with fits.open(path) as hdul:
            tables = _fits_tables(hdul)
            if not tables:
                raise AlmagestError("This FITS file has no table. For a data cube, use the FITS cube importer.")
            hdu = hdul[tables[0]]
            info.names = list(hdu.columns.names)
            info.units = {c.name: c.unit for c in hdu.columns if c.unit}
            if len(tables) > 1:
                info.notes.append(f"The file has {len(tables)} tables; only the first one is read.")
            epoch = [n for n in info.names if n.lower() == "ref_epoch"]
            if epoch and len(hdu.data):
                info.ref_epoch = _maybe_float([hdu.data[epoch[0]][0]], 0)
    else:
        tables = list(_votable(path, table_number=None).iter_tables())
        if not tables:
            raise AlmagestError("The VOTable file has no table.")
        info.names = [f.name for f in tables[0].fields]
        info.units = {f.name: str(f.unit) for f in tables[0].fields if f.unit is not None}
        if len(tables) > 1:
            info.notes.append(f"The file has {len(tables)} tables; only the first one is read.")
        epoch = [i for i, n in enumerate(info.names) if n.lower() == "ref_epoch"]
        if epoch and len(tables[0].array):
            info.ref_epoch = _maybe_float([tables[0].array[0][epoch[0]]], 0)
    _check_names(info.names)
    return info


def _maybe_float(values, index):
    try:
        value = float(values[index])
    except (IndexError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


# ---------------------------------------------------------------- conversion

def _text(column):
    mask = np.ma.getmaskarray(column)
    data = np.asarray(np.ma.getdata(column))
    if data.dtype.kind == "S":
        data = np.char.decode(data, "utf-8")
    elif data.dtype.kind == "f":
        mask = mask | ~np.isfinite(data)
        data = np.char.mod("%g", data)
    out = np.char.strip(data.astype(str))
    return np.where(mask | np.isin(out, _NULLS), "", out)


def _float(column, name):
    mask = np.ma.getmaskarray(column)
    data = np.asarray(np.ma.getdata(column))
    if data.dtype.kind in "fiu":
        out = data.astype(np.float64)
    elif data.dtype.kind in "SUO":
        text = _text(column)
        out = np.full(len(text), np.nan)
        filled = text != ""
        try:
            out[filled] = text[filled].astype(np.float64)
        except ValueError as e:
            raise AlmagestError(f"Column '{name}' has a value that is not a number ({e}).") from e
    else:
        raise AlmagestError(f"Column '{name}' is not numeric.")
    out[mask] = np.nan
    return out


def _source_id(column, name):
    """Exact int64 values; -1 marks a missing one."""
    mask = np.ma.getmaskarray(column)
    data = np.asarray(np.ma.getdata(column))
    if data.dtype.kind in "iu":
        if data.dtype.kind == "u" and data.size and data.max() > np.iinfo(np.int64).max:
            raise AlmagestError(f"Column '{name}' has a value too large for a Gaia source_id.")
        out = data.astype(np.int64)
    elif data.dtype.kind in "SUO":
        text = _text(column)
        # Gaia DR3 VOTable and TAP clients sometimes give the ID as text.
        bad = [t for t in np.unique(text) if t and not re.fullmatch(r"\d+", t)][:1]
        if bad:
            raise AlmagestError(f"Column '{name}' has '{bad[0]}', which is not an integer source_id.")
        try:
            out = np.array([int(t) if t else -1 for t in text], dtype=np.int64)
        except OverflowError as e:
            raise AlmagestError(f"Column '{name}' has a value too large for a Gaia source_id.") from e
    elif np.all(mask | ~np.isfinite(data)):
        out = np.full(len(data), -1, dtype=np.int64)
    else:
        raise AlmagestError(f"Column '{name}' is stored as floating point, so its digits are already lost. "
                            "Export it as a 64-bit integer, or unmap the source ID.")
    out[mask] = -1
    return out


def _convert(role, column, name):
    if role == "source_id":
        return _source_id(column, name)
    if role in TEXT_ROLES:
        return _text(column)
    return _float(column, name)


def unit_factor(role, unit, name):
    """Factor from the file's unit to the unit the core uses."""
    target = ROLES.get(role, (None, None))[1]
    if target is None or not unit:
        return 1.0
    from astropy import units as u
    try:
        return float(u.Unit(unit).to(u.Unit(target)))
    except (ValueError, TypeError) as e:
        raise AlmagestError(f"Column '{name}' has unit '{unit}', which cannot be converted to {target}.") from e


# ------------------------------------------------------------------- loading

def _read_text(info, wanted, progress, check):
    from astropy.io import ascii as asc
    size = os.path.getsize(info.path)
    stream, raw = _open(info.path)
    parts = {role: [] for role in wanted}
    columns = sorted(set(wanted.values()), key=info.names.index)
    with raw, stream:
        names, _, delimiter = _text_header(stream, info.kind)
        rest = b""
        while True:
            check()
            block = stream.read(BLOCK)
            if block:
                cut = block.rfind(b"\n") + 1
                chunk, rest = (rest + block[:cut], block[cut:]) if cut else (b"", rest + block)
            else:
                chunk, rest = rest, b""
            if chunk.strip():
                try:
                    table = asc.read(io.BytesIO(chunk).read().decode("utf-8"), format="fast_no_header",
                                     names=names, include_names=columns, delimiter=delimiter, guess=False,
                                     fill_values=[(n, "0") for n in _NULLS])
                except (asc.InconsistentTableError, asc.core.InconsistentTableError, ValueError) as e:
                    raise AlmagestError(f"The table is damaged: {e}") from e
                for role, name in wanted.items():
                    parts[role].append(_convert(role, table[name], name))
            progress(raw.tell() / size)
            if not block:
                break
    if not any(parts.values()):
        raise AlmagestError("The table has no rows.")
    return {role: np.concatenate(p) for role, p in parts.items()}


def load(info, mapping, progress=_nothing, cancelled=lambda: False):
    """Return ``{role: array}`` in core units, with NaN, -1 or "" for nulls."""
    def check():
        if cancelled():
            raise Cancelled()

    if info.kind in ("CSV", "ECSV"):
        data = _read_text(info, mapping, progress, check)
    else:
        check()
        if info.kind == "FITS":
            from astropy.io import fits
            from astropy.table import Table
            with fits.open(info.path) as hdul:
                table = Table.read(hdul[_fits_tables(hdul)[0]])
        else:
            votable = next(_votable(info.path).iter_tables())
            table = votable.to_table(use_names_over_ids=True)
        check()
        if not len(table):
            raise AlmagestError("The table has no rows.")
        data = {}
        for i, (role, name) in enumerate(mapping.items()):
            check()
            data[role] = _convert(role, np.ma.asarray(table[name]), name)
            progress((i + 1) / len(mapping))
    for role, name in mapping.items():
        factor = unit_factor(role, info.units.get(name), name)
        if factor != 1.0:
            data[role] = data[role] * factor
    return data
