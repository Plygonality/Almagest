# SPDX-License-Identifier: GPL-3.0-or-later
"""Lossless split of int64 Gaia source_id values into two int32 attributes.

Blender attributes have no 64-bit integer type, and a float32 or float64 cannot
hold every source_id: values above 2^53 lose digits.
"""

import numpy as np

_MASK = np.uint64(0xFFFFFFFF)
_SHIFT = np.uint64(32)


def split(ids):
    """Return ``(high, low)`` int32 arrays holding the raw bits of ``ids``."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError(f"source_id must be an integer array, not {ids.dtype}")
    bits = ids.astype(np.int64).view(np.uint64)
    high = (bits >> _SHIFT).astype(np.uint32).view(np.int32)
    low = (bits & _MASK).astype(np.uint32).view(np.int32)
    return high, low


def join(high, low):
    """Rebuild int64 source_id values from the two int32 arrays of ``split``."""
    high = np.ascontiguousarray(high, dtype=np.int32).view(np.uint32).astype(np.uint64)
    low = np.ascontiguousarray(low, dtype=np.int32).view(np.uint32).astype(np.uint64)
    return ((high << _SHIFT) | low).view(np.int64)
