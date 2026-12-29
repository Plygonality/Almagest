# Demo data: sources and licences

Both demo scenes use real observations. Nothing in them is synthetic.

## Pleiades (`gaia_dr4_pleiades.csv`)

- **Source:** Gaia archive, https://gea.esac.esa.int/archive/, table `gaiadr4.gaia_source` with `gaiadr4.ap_hot`.
- **Selection:** every source within 4 degrees of RA 56.75, Dec +24.12 (ICRS) with G <= 12; 2,853 rows. No parallax cut.
- **Downloaded:** December 2026, in four G ranges (up to 9.5, 10.7, 11.4 and 12) that were joined unchanged.
- **Credit:** ESA/Gaia/DPAC. See "Gaia credit" in the README for the full text.
- **Licence:** CC BY-NC 3.0 IGO (non-commercial), https://www.cosmos.esa.int/web/gaia-users/license. This also limits the scene and its renders.

The query of the last range; the other three only differ in the two magnitude limits:

```sql
SELECT
  gs.source_id,
  gs.ra,
  gs.dec,
  gs.parallax,
  gs.parallax_error,
  gs.distance_gspphot,
  gs.phot_g_mean_mag,
  gs.bp_rp,
  gs.ruwe,
  gs.ref_epoch,
  gs.tentative_parallax_bias,
  gs.teff,
  gs.logg,
  gs.mh,
  gs.ag,
  gs.ebpminrp,
  gs.astrometry_origin,
  gs.ap_origin,
  hs.flags_esphs
FROM gaiadr4.gaia_source AS gs
  LEFT JOIN gaiadr4.ap_hot AS hs ON hs.source_id = gs.source_id
WHERE gs.phot_g_mean_mag <= 12
  AND gs.phot_g_mean_mag > 11.4
  AND 1 = CONTAINS(POINT('ICRS', gs.ra, gs.dec), CIRCLE('ICRS', 56.75, 24.12, 4))
```

## NGC 2403 (`NGC2403-HR-cube.fits`, 154 MB, not in this repository)

- **Source:** The Westerbork HALOGAS Survey, Data Release 1, version 2: https://doi.org/10.5281/zenodo.3715549
- **File MD5:** ec939141afc47eac2ce9f059e5105c11
- **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- **Credit:** Heald et al. 2011, https://doi.org/10.1051/0004-6361/201015938. For NGC 2403 the authors also ask to cite Fraternali et al. 2002, https://doi.org/10.1086/340358.
- **Acknowledgement:** This research made use of data from WSRT HALOGAS-DR1. The Westerbork Synthesis Radio Telescope is operated by ASTRON (Netherlands Institute for Radio Astronomy) with support from the Netherlands Foundation for Scientific Research NWO.
- **Changes:** values below the 97th percentile are set to 0 and values above the 99.95th to 1, with an asinh stretch.

The third axis is velocity. The depth in the scene is a free choice, so the result is not the 3D shape of the galaxy.
