# Fixtures

## proxima_dr4.csv: real data

Proxima Centauri from the Gaia archive (https://gea.esac.esa.int/tap-server/tap/sync), retrieved 2026-12-29.
Credit: ESA/Gaia/DPAC. Licence: CC BY-NC 3.0 IGO, https://www.cosmos.esa.int/web/gaia-users/license

The DR4 `source_id` was looked up, not carried over from DR3:

1. Position search in DR4. It returned one source.

```sql
SELECT source_id, ra, dec, parallax, phot_g_mean_mag, ref_epoch
FROM gaiadr4.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',217.3916,-62.6759,0.01)) AND parallax > 500
```

2. ESA's DR3 to DR4 crossmatch. It lists the same source with `probable_match = true`, and rejects a second one.

```sql
SELECT * FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id = 5853498713190525696
```

3. The query that produced the fixture:

```sql
SELECT source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias, phot_g_mean_mag, bp_rp, teff, logg, mh, ag,
  ebpminrp, distance_gspphot, ruwe, ref_epoch, astrometry_origin, ap_origin
FROM gaiadr4.gaia_source
WHERE source_id = 5853498713190525696
```

All other test data is synthetic and generated inside the tests.
