# SPDX-License-Identifier: GPL-3.0-or-later
"""HEALPix geometry with NumPy: pixel centres, pixel numbers and bilinear interpolation.

Written from the equations of Gorski et al. 2005, https://arxiv.org/abs/astro-ph/0409513.
Tested against healpy, which has no Windows build and is therefore not used here.
"""

from functools import lru_cache

import numpy as np



def _ring(nside, ring):
    """First pixel, length, z and phase of a ring. Rings run from 1 (north) to 4 nside - 1."""
    ring = np.asarray(ring, np.int64)
    north = np.minimum(ring, 4 * nside - ring)
    cap = north < nside
    length = np.where(cap, 4 * north, 4 * nside)
    z = np.where(cap, 1 - north**2 / (3.0 * nside**2), (2 * nside - north) * 2 / (3.0 * nside))
    shifted = cap | ((north - nside) % 2 == 0)
    first = np.where(cap, 2 * north * (north - 1), 2 * nside * (nside - 1) + (north - nside) * 4 * nside)
    south = ring != north
    first = np.where(south, 12 * nside**2 - first - length, first)
    return first, length, np.where(south, -z, z), np.where(shifted, 0.5, 0.0)


def ring_centres(nside):
    """``(z, phi)`` of every pixel, in ring order."""
    first, length, z, phase = _ring(nside, np.arange(1, 4 * nside))
    index = np.arange(12 * nside**2) - np.repeat(first, length)
    return np.repeat(z, length), (index + np.repeat(phase, length)) * 2 * np.pi / np.repeat(length, length)


def _spread(v):
    """Put a zero bit between all bits."""
    v = v.astype(np.int64)
    for shift, mask in ((16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F),
                        (2, 0x3333333333333333), (1, 0x5555555555555555)):
        v = (v | (v << shift)) & mask
    return v


def nested(nside, z, phi):
    """Nested pixel number of a direction."""
    z, tt = np.asarray(z, np.float64), np.mod(np.asarray(phi, np.float64) * 2 / np.pi, 4.0)
    # Belt: lines of constant pixel edge run diagonally in (z, phi).
    up = np.floor(nside * (0.5 + tt - 0.75 * z)).astype(np.int64)
    down = np.floor(nside * (0.5 + tt + 0.75 * z)).astype(np.int64)
    fu, fd = up // nside, down // nside
    face = np.where(fu == fd, fu % 4 + 4, np.where(fu < fd, fu % 4, fd % 4 + 8))
    x, y = down % nside, nside - 1 - up % nside
    # Caps
    base = np.minimum(tt.astype(np.int64), 3)
    part = tt - base
    root = nside * np.sqrt(np.maximum(3 * (1 - np.abs(z)), 0))
    a = np.minimum((part * root).astype(np.int64), nside - 1)
    b = np.minimum(((1 - part) * root).astype(np.int64), nside - 1)
    cap, north = np.abs(z) > 2 / 3, z > 0
    face = np.where(cap, np.where(north, base, base + 8), face)
    x = np.where(cap, np.where(north, nside - 1 - b, a), x)
    y = np.where(cap, np.where(north, nside - 1 - a, b), y)
    return face * nside**2 + _spread(x) + 2 * _spread(y)


@lru_cache(maxsize=1)
def ring_to_nested(nside):
    return nested(nside, *ring_centres(nside))


def interpolation(nside, z, phi):
    """``(pixels, weights)``, both (4, n), in ring order.

    Linear in longitude on the rings above and below, then linear in colatitude. Beyond the
    first or last ring, the four polar pixels are averaged in.
    """
    z = np.asarray(z, np.float64)
    phi = np.mod(np.asarray(phi, np.float64), 2 * np.pi)
    az = np.abs(z)
    belt = np.floor(nside * (2 - 1.5 * z)).astype(np.int64)
    cap = np.floor(nside * np.sqrt(np.maximum(3 * (1 - az), 0))).astype(np.int64)
    above = np.where(az <= 2 / 3, belt, np.where(z > 0, cap, 4 * nside - cap - 1))
    above = np.clip(above, 0, 4 * nside - 1)            # 0: above the first ring
    theta = np.arccos(np.clip(z, -1, 1))
    pixels, weights = np.empty((4, len(z)), np.int64), np.empty((4, len(z)))
    thetas = []
    for k, ring in enumerate((above, above + 1)):
        first, length, zr, phase = _ring(nside, np.clip(ring, 1, 4 * nside - 1))
        at = phi * length / (2 * np.pi) - phase
        left = np.floor(at).astype(np.int64)
        f = at - left
        pixels[2 * k], pixels[2 * k + 1] = first + left % length, first + (left + 1) % length
        weights[2 * k], weights[2 * k + 1] = 1 - f, f
        thetas.append(np.arccos(zr))
    top, bottom = above == 0, above == 4 * nside - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(top, theta / thetas[1], np.where(bottom, (theta - thetas[0]) / (np.pi - thetas[0]),
                                                      (theta - thetas[0]) / (thetas[1] - thetas[0])))
    t = np.clip(t, 0, 1)
    weights[:2] *= 1 - t
    weights[2:] *= t
    for pole, rows, near, offset in ((top, (0, 1), (2, 3), 0), (bottom, (2, 3), (0, 1), 12 * nside**2 - 4)):
        if pole.any():
            # The pole itself is the mean of its four pixels.
            share = (weights[rows[0], pole] + weights[rows[1], pole]) / 4
            for r, n in zip(rows, near):
                pixels[r, pole] = offset + (pixels[n, pole] - offset + 2) % 4
                weights[r, pole] = share
                weights[n, pole] += share
    return pixels, weights
