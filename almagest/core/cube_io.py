# SPDX-License-Identifier: GPL-3.0-or-later
"""Find and read 3D images in FITS files, one slab of planes at a time.

FITS stores NAXIS1 fastest, so astropy arrays are indexed [axis3, axis2, axis1].
Shapes here are always in FITS order, NAXIS1 first; arrays are in NumPy order.
"""

import contextlib
import gzip
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field

from . import AlmagestError, Cancelled

COPY_BLOCK = 8 * 1024 * 1024
SLAB_BYTES = 64 * 1024 * 1024
DISK_MARGIN = 100 * 1024 * 1024


def _nothing(*_args):
    return None


@dataclass
class HduInfo:
    index: int
    name: str
    shape: tuple                # NAXIS1 first
    bitpix: int = 0
    unit: str = ""
    compressed: bool = False
    keep: tuple = ()            # the FITS axes (0-based) that become X, Y, Z
    problem: str = ""           # why it cannot be imported, or ""
    header: object = None       # of a usable cube

    @property
    def usable(self):
        return not self.problem

    @property
    def volume_shape(self):
        return tuple(self.shape[i] for i in self.keep)

    @property
    def source_bytes(self):
        n = abs(self.bitpix) // 8
        for length in self.shape:
            n *= length
        return n


@dataclass
class CubeFile:
    path: str
    gzipped: bool
    size: int                   # bytes when not gzipped, from the headers
    hdus: list = field(default_factory=list)

    @property
    def cubes(self):
        return [h for h in self.hdus if h.usable]


def choose_axes(shape):
    """Return ``(keep, problem)`` for FITS axis lengths."""
    size = " x ".join(map(str, shape))
    if not shape or 0 in shape:
        return (), "no image data"
    if len(shape) == 3:
        return (0, 1, 2), ""
    if len(shape) == 4:
        single = [i for i, n in enumerate(shape) if n == 1]
        if len(single) == 1:
            return tuple(i for i in range(4) if i != single[0]), ""
        return (), f"4D ({size}): exactly one axis must have length 1"
    return (), f"{len(shape)}D ({size}): a cube needs 3 axes"


def _is_gzip(path):
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


@contextlib.contextmanager
def _open(path):
    """Open a FITS file so that large and scaled images can be read in sections."""
    from astropy.io import fits
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # memmap=False: astropy refuses to memory-map scaled images.
            hdul = fits.open(path, memmap=False)
    except OSError as e:
        raise AlmagestError(f"Cannot read this as a FITS file: {e}") from e
    with hdul:
        yield hdul


def _describe(index, hdu):
    from astropy.io import fits
    name = hdu.name or ("PRIMARY" if index == 0 else "")
    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        return HduInfo(index, name, (), problem="a table, not an image")
    header = hdu.header
    shape = tuple(int(header[f"NAXIS{i + 1}"]) for i in range(header["NAXIS"]))
    keep, problem = choose_axes(shape)
    return HduInfo(index, name, shape, int(header["BITPIX"]), str(header.get("BUNIT", "")).strip(),
                   isinstance(hdu, fits.CompImageHDU), keep, problem, None if problem else header.copy())


def inspect(path):
    """List every HDU from the headers. Gzipped files are streamed, not stored."""
    if not os.path.isfile(path):
        raise AlmagestError(f"File not found: {path}")
    gzipped = _is_gzip(path)
    with (gzip.open(path) if gzipped else open(path, "rb")) as f:
        try:
            head = f.read(9)
        except (OSError, EOFError) as e:
            raise AlmagestError(f"The gzip file is damaged: {e}") from e
    if head != b"SIMPLE  =":
        raise AlmagestError("Not a FITS file.")
    try:
        with _open(path) as hdul, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hdus = [_describe(i, h) for i, h in enumerate(hdul)]
            last = hdul[-1].fileinfo()
            size = last["datLoc"] + last["datSpan"]
    except (OSError, EOFError, KeyError, ValueError) as e:
        raise AlmagestError(f"The FITS file is damaged: {e}") from e
    return CubeFile(path, gzipped, size, hdus)


def select(info, index):
    """The chosen HDU, or a clear error."""
    if index is None:
        if len(info.cubes) == 1:
            return info.cubes[0]
        if info.cubes:
            raise AlmagestError("The file has several cubes. Choose one: "
                                + ", ".join(f"{h.index} {h.name}".strip() for h in info.cubes) + ".")
        raise AlmagestError("The file has no data cube. "
                            + "; ".join(f"HDU {h.index}: {h.problem}" for h in info.hdus) + ".")
    if not 0 <= index < len(info.hdus):
        raise AlmagestError(f"The file has no HDU {index}.")
    if not info.hdus[index].usable:
        raise AlmagestError(f"HDU {index} cannot be imported: {info.hdus[index].problem}.")
    return info.hdus[index]


@contextlib.contextmanager
def plain_file(info, progress=_nothing, cancelled=lambda: False, temp_dir=None):
    """Yield the path of an uncompressed file; a temporary one is always removed."""
    if not info.gzipped:
        yield info.path
        return
    folder = temp_dir or tempfile.gettempdir()
    free = shutil.disk_usage(folder).free
    if free < info.size + DISK_MARGIN:
        raise AlmagestError(f"Not enough disk space to decompress the file in {folder}: "
                            f"{(info.size + DISK_MARGIN) / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free.")
    handle, temp = tempfile.mkstemp(prefix="almagest_", suffix=".fits", dir=folder)
    try:
        packed = os.path.getsize(info.path)
        with os.fdopen(handle, "wb") as out, open(info.path, "rb") as raw, gzip.GzipFile(fileobj=raw) as stream:
            while True:
                if cancelled():
                    raise Cancelled()
                try:
                    block = stream.read(COPY_BLOCK)
                except (EOFError, gzip.BadGzipFile, gzip.zlib.error) as e:
                    raise AlmagestError(f"The gzip file is damaged: {e}") from e
                if not block:
                    break
                try:
                    out.write(block)
                except OSError as e:
                    raise AlmagestError(f"Cannot write the temporary file in {folder}: {e}") from e
                progress(raw.tell() / packed)
        yield temp
    finally:
        os.unlink(temp)


def slab_planes(hdu_info, tile_planes=1, slab_bytes=SLAB_BYTES):
    """How many planes to read at once: about 64 MB, and whole compression tiles."""
    nx, ny, nz = hdu_info.volume_shape
    planes = max(1, slab_bytes // (nx * ny * abs(hdu_info.bitpix) // 8))
    return min(nz, max(1, planes // tile_planes) * tile_planes)


@contextlib.contextmanager
def open_cube(path, hdu_info, planes=None):
    """Yield ``(header, hdul, slabs)``; slabs(start, stop) gives ``(first_plane, array[z, y, x])``.

    astropy applies BSCALE and BZERO and turns BLANK into NaN.
    """
    with _open(path) as hdul:
        hdu = hdul[hdu_info.index]
        where = hdu.fileinfo()
        if hdu_info.compressed:
            tiles = tuple(reversed(hdu.tile_shape))         # FITS order
            tile_planes, needed = tiles[hdu_info.keep[2]], where["datSpan"]
        else:
            tile_planes, needed = 1, hdu_info.source_bytes
        if os.path.getsize(path) < where["datLoc"] + needed:
            raise AlmagestError("The file is incomplete: it is shorter than its header says.")
        count = planes or slab_planes(hdu_info, tile_planes)
        nx, ny, nz = hdu_info.volume_shape

        def slabs(start=0, stop=nz):
            for z in range(start, stop, count):
                index = [0] * len(hdu_info.shape)           # FITS order; 0 on the dropped axis
                for axis, part in zip(hdu_info.keep, (slice(None), slice(None), slice(z, min(z + count, stop)))):
                    index[axis] = part
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        data = hdu.section[tuple(reversed(index))]
                except (OSError, ValueError, TypeError, RuntimeError) as e:
                    raise AlmagestError(f"The image data is damaged: {e}") from e
                # astropy may keep the length-1 axis of a 4D image. Removing it moves no voxel.
                planes_read = min(count, stop - z)
                if data.size != planes_read * ny * nx:
                    raise AlmagestError("The image data is damaged: a part is missing.")
                yield z, data.reshape(planes_read, ny, nx)

        yield hdu.header, hdul, slabs
