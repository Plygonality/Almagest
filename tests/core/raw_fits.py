"""Synthetic FITS cubes without any FITS library. Used by the core and Blender tests."""

import numpy as np


def raw_fits(path, shape, bright, value=9.0, cards=()):
    """Build a float32 file byte by byte, so no library decides the axis order.

    shape and bright are (NAXIS1, NAXIS2, ...) and a 1-based FITS pixel.
    """
    head = [("SIMPLE", "T"), ("BITPIX", "-32"), ("NAXIS", str(len(shape)))]
    head += [(f"NAXIS{i + 1}", str(n)) for i, n in enumerate(shape)] + list(cards)
    text = "".join(f"{k:<8}= {v:>20}".ljust(80) for k, v in head) + "END".ljust(80)
    offset, stride = 0, 1
    for n, p in zip(shape, bright):
        offset, stride = offset + (p - 1) * stride, stride * n
    data = np.zeros(stride, ">f4")
    data[offset] = value
    body = data.tobytes()
    path.write_bytes(text.ljust(-(-len(text) // 2880) * 2880).encode() + body.ljust(-(-len(body) // 2880) * 2880, b"\0"))
    return path
