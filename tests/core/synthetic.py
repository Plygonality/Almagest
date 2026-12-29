"""Synthetic catalogue rows. Not real stars."""

import numpy as np

from almagest.core import pipeline


def data(n=1, **columns):
    """Role arrays for n synthetic stars: 10 mas, S/N 100, G = 5, all else null-free."""
    base = dict(source_id=np.arange(1, n + 1, dtype=np.int64), ra=np.linspace(10, 50, n), dec=np.zeros(n),
                parallax=np.full(n, 10.0), parallax_error=np.full(n, 0.1), g_mag=np.full(n, 5.0),
                bp_rp=np.full(n, 0.8), teff=np.full(n, 5800.0), logg=np.full(n, 4.4), mh=np.zeros(n),
                ag=np.zeros(n), ebpminrp=np.zeros(n), ruwe=np.ones(n), distance=np.full(n, 200.0),
                ref_epoch=np.full(n, 2017.5))
    for key, value in columns.items():
        if value is None:
            base.pop(key, None)
        else:
            base[key] = np.asarray(value)
    return base


def run(d, release="DR4", **options):
    return pipeline.process(d, pipeline.Options(**options), release)


def has(stars, bit):
    return (stars.arrays["flags"] & bit) != 0
