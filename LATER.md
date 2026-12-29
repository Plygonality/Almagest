# Later

Not in version 1, on purpose.

**Out of scope in the original plan**
- Live archive queries from inside Blender
- 2D FITS images
- Proper-motion animation
- Galaxy generators
- Fulldome tooling
- Blender versions before 5.2

**Found while building**
- Take the parallaxes that DR4 is missing for about 3 million binaries from the `nss_*` tables.
- Read the headers of very large `.fits.gz` files in the background.
- Find out why EEVEE draws point-cloud stars at 64% of the Cycles brightness.
- List and clean up VDB files that no scene uses.
- Add macOS builds.
- Dust beyond 1,250 pc. The map of Zenodo record 11448780 reaches 2.8 kpc, but its public files sample the sky every degree, about 35 pc at 2 kpc: too coarse for single clouds. It also comes as NumPy pickles, which can run code when opened.
- Remove the continuum and match the sharpness of cubes before combining them.
