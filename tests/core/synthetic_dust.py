"""A small synthetic file with the layout of the real dust map."""

import numpy as np
from astropy.io import fits

from almagest.core import healpix


def write_map(path, density, nside=16, radii=np.geomspace(70, 1250, 120), bad=()):
    """density(x, y, z) in galactic parsec. bad: (shell, pixel) pairs set to 0."""
    radii = np.asarray(radii, np.float32)
    z, phi = healpix.ring_centres(nside)
    r = np.sqrt(1 - z**2)
    unit = np.empty((3, len(z)))
    unit[:, healpix.ring_to_nested(nside)] = r * np.cos(phi), r * np.sin(phi), z
    data = np.stack([density(*(unit * d)) for d in radii.astype("f8")]).astype(np.float32)
    for shell, pixel in bad:
        data[shell, pixel] = 0
    mean = fits.ImageHDU(data, name="MEAN")
    mean.header.update(NSIDE=nside, ORDERING="NEST", CUNIT="synthetic")
    table = fits.BinTableHDU.from_columns([fits.Column("radial pixel centers", "E", array=radii)],
                                          name="RADIAL PIXEL CENTERS")
    table.header["CUNIT"] = "pc"
    fits.HDUList([fits.PrimaryHDU(), mean, table]).writeto(path, overwrite=True)
    return str(path)


def blob(centre, width):
    """A round cloud with a little dust everywhere."""
    def density(x, y, z):
        d2 = sum((a - c)**2 for a, c in zip((x, y, z), centre))
        return 1e-4 + np.exp(-d2 / (2 * width**2))
    return density
