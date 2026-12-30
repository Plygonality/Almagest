# Almagest

![Almagest: the Crab Nebula as Gaussian splats, 416,573 measured points in chosen colours](docs/images/almagest-1.1-banner.jpg)

Image: Crab Nebula, data from Martin et al. (2021). [Sources of the images](docs/images/SOURCES.md).

Import Gaia star catalogues and FITS data cubes into Blender with scientifically correct positions, colour and brightness.

The name comes from the *Almagest*, Ptolemy's 2nd-century treatise on astronomy, which contains a catalogue of about a thousand stars.

Almagest is an independent project. It is not made, endorsed or supported by ESA, the Gaia mission or DPAC.

- **Gaia catalogues** become native point clouds, with every value stored as an attribute.
- **FITS cubes** become OpenVDB volumes, or Gaussian splats in Blender 5.3, whose values can be traced back to the original unit.
- **Regions of space**: the dust clouds within about 4,000 light-years, at their real distance, from a 3D map based on Gaia.
- **Nebulae**: cubes combined with a colour for each element, or tables of measured 3D points.
- **Every import has a report** of what was read, left out and assumed. The totals must add up, or the import fails.
- **No network access, no telemetry.**

## Video: how to use Almagest

[![Play the video: Blender with the Crab Nebula and the Almagest panel, where you set the colour of each element](docs/images/almagest-1.1-video.jpg)](https://plygonality.github.io/art/tools/almagest-how-to.mp4)

Click the image to play it: 89 seconds, no sound. It shows how to install Almagest and import the Crab Nebula, the dust in Orion and the Pleiades. Waiting times are cut and the mouse pointer is drawn in. It is also on the [Almagest page](https://plygonality.github.io/tools/almagest.html). Data: Martin et al. (2021); Edenhofer et al. (2024), CC BY 4.0; ESA/Gaia/DPAC, CC BY-NC 3.0 IGO.

## Requirements

Blender 5.2 LTS or 5.3, on Windows x64, Linux x64 or a Mac with Apple Silicon (M1 or newer). Gaussian splats need 5.3; Blender 5.2 can only export them. The automatic tests pass on Linux in Blender 5.2.6 and 5.3.1, and on a Mac in 5.3.1. On Windows, version 1.1 was installed and used by hand with Blender 5.3.1. On a Mac, nobody has used it by hand yet.

## Install

1. Download the zip for your system from the [releases page](https://github.com/Plygonality/Almagest/releases), or build it yourself (see [Build and test](#build-and-test)).
2. In Blender: Edit > Preferences > Get Extensions > arrow menu > Install from Disk, and choose the zip.
3. Enable **Almagest**. Everything is in File > Import and in the **Almagest** tab of the 3D viewport sidebar (N).

## Import stars

1. In the Almagest tab, open **Archive Query**, choose a release and limits, and press **Copy ADQL**.
2. Paste the query in the ADQL form of the [Gaia archive](https://gea.esac.esa.int/archive/) and download the result.
3. File > Import > **Gaia Catalogue (Almagest)**. CSV, ECSV, VOTable and FITS tables work, also gzipped CSV, ECSV and VOTable.
4. Check the release and columns in the dialog, then import. Press Esc to cancel.

With the stars selected, the sidebar sets the look:

| Setting | Meaning |
|---|---|
| Mode: Screen | Every star has the same size in the image; brightness follows its apparent magnitude at the scene camera. |
| Mode: Physical Falloff | Every star has the same size in space; distance dims it by itself. Stars smaller than a pixel render noisy. |
| Exposure | Brightness in stops: +1 is twice as bright. |
| Star Size, Star Radius | Width in pixels (Screen), or radius in Blender units (Physical). |
| Magnitude Limit | Hides stars fainter than this G magnitude. Stars without a magnitude stay. |

If far stars are missing, raise the clip end of the camera and the viewport. The sidebar warns about the camera.

## Import a region of space

1. Download `mean_and_std_healpix.fits` (3.25 GB) once from [Zenodo](https://doi.org/10.5281/zenodo.10658339). Almagest never goes online itself.
2. File > Import > **Region of Space (Almagest)**, and choose that file. Almagest remembers it.
3. Pick one of 98 known clouds, such as Orion, Taurus or Perseus, or enter any position, distance and size.
4. Import as a volume or as splats. If Gaia stars are in the scene, the dust takes over their scale and axes and lands at the right place among them.

The map gives the density of dust between about 70 and 1,250 pc (225 to 4,060 light-years) from the Sun. It shows where the clouds are, not how they glow: the colours are chosen.

## Import a nebula

**Several cubes, one colour each.** File > Import > **FITS Cubes by Element (Almagest)**. Select up to three cubes of the same object together. Or select one cube along wavelength, raise **Elements**, and enter the rest wavelength of each line, such as `6562.8 Angstrom`. The first cube gives the grid; the others are placed on it by sky position and velocity.

**Measured 3D points.** File > Import > **3D Points (Almagest)**. Choose the columns for the position and for one to three values. If every value has its own file, select the files together. Tables work, and also FITS images with one row per point.

**Color Contrast** in the sidebar makes the strongest element win the colour. At 1 the colours mix by the light of each element. The brightness never changes with it.

The Crab Nebula, from the [public data](https://github.com/thomasorb/M1_paper) of [Martin et al. (2021)](https://arxiv.org/abs/2101.02709): select `3dmap_XYZflux.fits`, `3dmap_XYZnii_ha.fits` and `3dmap_XYZsii_ha.fits` together. X is column 3, Y is column 1 and Z is column 2. Set **Values Are** to Total and Ratios, and use column 4 of each file as value 1, 2 and 3. +X then points towards the Earth.

## Import a cube

1. File > Import > **FITS Cube (Almagest)**. `.fits`, `.fits.gz` and tile-compressed files work.
2. Choose the image if the file has several. It must have three axes, or four with one of length 1.
3. If an axis is spectral, set its **Depth**. The file cannot know this: velocity is not distance.
4. Choose **Volume** or **Gaussian Splats** (Blender 5.3).
5. Import, then set **Strength** and **Color** in the sidebar.

### Volume or splats

| | Volume | Gaussian splats |
|---|---|---|
| Bright parts | Light keeps adding up | Light levels off towards the full colour |
| Detail | Up to the voxel budget | Up to the splat budget; the faintest cells, with at most 1% of the light, are left out |
| Colour | One colour, by element, or your own material | One colour, by value, by velocity, or by element |
| Stored in | A VDB file | The `.blend` file |

The splats are calculated directly from the values. Nothing is trained or invented, and the report says how much of the light was kept. Colours by value or velocity are a way to show the data, not what the eye would see. By velocity, red is the end that moves away.

**Export Splats (.ply)** saves a volume or splat object for other programs and web viewers, also in Blender 5.2.

### Files

The volume is stored as a VDB file in `almagest_cache` beside your `.blend` file. If the scene is not saved yet, it goes to the folder shown in the dialog, which you can change there and in the preferences. **Copy VDB to Project** brings it along later. Undo removes the object but leaves the VDB file on disk.

Cubes above the voxel budget are reduced by averaging blocks. Values below the low percentile are stored as 0 and above the high one as 1. The report counts them.

## Formulas

### Stars

| Quantity | Formula |
|---|---|
| Parallax | ϖ = parallax − tentative_parallax_bias (DR4). DR3 has no such column; you can set a constant instead. |
| Distance | d = 1000 / ϖ parsec, with ϖ in mas |
| Default limit | ϖ / parallax_error ≥ 10 |
| Position (ICRS) | x = d cos δ cos α, y = d cos δ sin α, z = d sin δ; the Sun is the origin |
| Absolute magnitude | M_G = G + 5 − 5 log₁₀ d − A_G |
| Luminosity | L = 10^(−0.4 M_G): relative, G band, not bolometric |
| Emission, Screen | 100 L / D² · 2^exposure, with D the distance to the camera in parsec. Apparent magnitude 0 emits 1 at exposure 0. |
| Emission, Physical | L · 2^exposure |
| Colour | Planck spectrum × CIE 1931 2° observer, to linear Rec.709 with luminance 1. Colours outside the gamut are mixed with white. |

The bias is subtracted, [as ESA states](https://www.cosmos.esa.int/web/gaia/dr4-parallax-bias-correction). The temperature comes from the catalogue. Without one, it is estimated from BP−RP with [Mucciarelli, Bellazzini & Massari 2021](https://arxiv.org/abs/2106.03882), inside the valid colour range only. Without either, the star is neutral white.

### Cubes

With *low* and *high* the values at the two percentiles, and x = (value − low) / (high − low), limited to 0 to 1:

| Stretch | Stored value |
|---|---|
| Linear | x |
| Log | ln(1000 x + 1) / ln(1001) |
| Asinh | asinh(10 x) / asinh(10) |

Splats are round, with σ = 0.6 of the size of a nearly cubic cell of volume V. A splat with mean stored value v gets opacity 1 − exp(−v · strength · V / 2πσ²). Overlapping splats then show 1 − exp(−τ), where τ is the light the volume emits along the same line.

With several elements, a place with the light vᵢ·strengthᵢ of each element gets the sum of these as brightness, and the mean of the element colours as colour. The weight of each colour is its share of the light, raised to the power Color Contrast.

NAXIS1, NAXIS2 and NAXIS3 become X, Y and Z, and nothing is flipped. Normally RA then increases towards −X, and the cube looks as it does on the sky when seen from +Z. The report states both.

### Regions, velocities and points

- **Dust** is interpolated as in the script of the map's authors: linear in the logarithm of the density, between the four nearest directions and then between two distances. For Perseus and Orion the result differs from theirs by less than one part in a million.
- **Velocities** of cubes that are combined are radio velocities, c (1 − f / f₀). Wavelengths, frequencies and optical velocities are converted first.
- **Points** become one splat each, at the measured position. Their size is the median distance to the nearest point, because the table holds no size. In a volume, every voxel holds the sum of its points.
- **Total and Ratios:** with total T and ratios r₂ and r₃ to the first element, the elements get T / (1 + r₂ + r₃) times 1, r₂ and r₃.

## Stored data

- **Stars, per point:** `alm_color`, `alm_teff`, `alm_g_mag`, `alm_abs_mag`, `alm_luminosity`, `alm_distance` (pc), `alm_parallax_snr`, `alm_ruwe`, `alm_flags`, `alm_distance_method`, `alm_teff_source`, `alm_source_id_high`, `alm_source_id_low`.
- **`source_id`** needs 64 bits, which Blender attributes do not have. `read_source_ids()` in `almagest/blender/pointcloud.py` joins the two halves exactly. An ID is only unique within one Gaia release.
- **Objects:** the full report as JSON in the custom property `alm_report`, and as readable text in the Text Editor. The VDB file holds the cube's report too.

## Limitations

**Stars**
- 1000 / parallax is only a good distance for precise parallaxes. Lowering the S/N limit makes distances less reliable.
- Stars do not move: proper motion and orbits are ignored. Positions belong to the catalogue's epoch: J2016.0 for DR3, J2017.5 for DR4.
- Known DR4 issues: about 3 million binaries have no parallax and are counted as excluded; 71,213 sources have wrong temperature and extinction. **Mark Wrong Temperatures** in the query identifies those. See [ESA's list](https://www.cosmos.esa.int/web/gaia/dr4-known-issues).
- The very brightest stars in the sky can be missing from Gaia.
- Positions are stored in 32 bits, about 7 digits.
- In Cycles at default settings, light adds up over at most 9 overlapping stars.
- EEVEE draws stars at about 64% of the brightness that Cycles gives. Use Cycles when absolute brightness matters.
- Screen mode depends on the scene camera and shows correct brightness for one camera at a time.

**Regions**
- A pixel of the map is 0.23° on the sky, which is 1.6 pc at 400 pc. Its steps in distance are 0.6 pc at 100 pc, 2.3 pc at 400 pc and 5.7 pc at 1,000 pc. Real photos show far finer detail. Almagest does not add any.
- Distances are less certain than positions on the sky, so clouds look stretched along the line towards the Sun.
- Dust thinner than the low percentile is left out. This also hides the edges of the box. The report counts it.
- The density is relative (extinction per parsec in the unit of the map), not a number of particles.
- Nebulae beyond about 1,250 pc, such as the Eagle Nebula or the Crab, are not in this map. The maps that reach further are much coarser.

**Elements and points**
- Starlight in a cube along wavelength is not removed. Subtract the continuum first, or stars become streaks along the velocity axis.
- Differences between the velocity frames of cubes give a warning. They are not corrected.
- Cubes are not brought to the same sharpness before they are combined.

**Cubes**
- A spectral cube is not a 3D shape. Its depth is your choice.
- Channels are drawn evenly spaced, even if their velocities or wavelengths are not. The report says so when that happens.
- The sky is treated as flat with the pixel scale of the central pixel, which is inexact for very wide fields.
- Clipped values cannot be recovered from the volume or the splats.
- Splats: Cycles cuts off faint splats, so Almagest raises their opacity by 0.01 when the scene uses Cycles. In the tests, splats gave 97 to 99% of the expected light. EEVEE was within about 2% on one cube, measured without a graphics card.
- Splats: an orthographic camera that looks exactly along an axis can show nothing in Cycles 5.3.1. Turn it slightly. The sidebar warns when the camera is orthographic.
- Splats: each one is moved by up to half a cell, in a fixed pattern. Without this, the grid shows as lines, and EEVEE loses light when it looks straight at it.
- The dialog of a very large `.fits.gz` opens slowly, because the headers must be decompressed first.

## Performance

Synthetic data, full import in Blender 5.2.6, headless, on a Linux cloud machine (4 threads, Xeon 2.3 GHz). Your computer will differ; measure it with `tools/benchmark.py`.

| Input | Time | Added memory |
|---|---|---|
| 10,000 stars, CSV | 0.8 s | 118 MB |
| 100,000 stars, CSV | 0.8 s | 176 MB |
| 1,000,000 stars, CSV | 5.1 s | 917 MB |
| 128³ cube | 0.5 s | 77 MB |
| 256³ cube | 1.1 s | 344 MB |
| 512³ cube, full resolution | 9.3 s | 2,096 MB |

The same cube as volume and as splats: NGC 2403 (800 × 800 × 60), Cycles on the processor, 500 × 500 pixels, 64 samples, Blender 5.3.1. Not measured on a graphics card.

| | Render time | Peak memory |
|---|---|---|
| Volume | 9.3 to 10.6 s | 710 to 740 MB |
| 355,289 splats | 4.2 to 5.3 s | 411 to 432 MB |
| 1,291,580 splats | 5.1 to 6.6 s | 656 to 682 MB |

## Build and test

You need Python 3.13 and Blender 5.2. The first run downloads the pinned wheels from PyPI.

```
python -m pip install -r tests/requirements.txt
python run_tests.py PATH_TO_BLENDER
```

This runs the core tests, builds and validates the three zips into `build/`, and tests the installed zip in a temporary Blender profile. Add `--ui` to also drive the real interface.

- `python tools/inject_bugs.py PATH_TO_BLENDER` proves that eight known bugs make tests fail.
- `python tools/benchmark.py PATH_TO_BLENDER` measures the table above.
- `tools/make_clouds.py` builds the list of clouds from the table of its paper.
- [`demo/`](demo) builds two scenes from real data. Sources and licences are in [`demo/SOURCES.md`](demo/SOURCES.md).

## Related tools

These were compared by their pages, papers and code. They were not run, and no code was copied from them.

- [FRELLED](https://arxiv.org/abs/2501.02919) by Rhys Taylor opens FITS cubes in Blender to find and measure sources. The 2025 paper describes version 5.0, for Blender 2.79. If you want to analyse a cube rather than render it, use FRELLED.
- [Astronomical](https://github.com/bjoernbethge/astronomical) by bjoernbethge loads star catalogues into Blender.
- [Gaia Sky](https://github.com/vga101/gaiasky) is a separate program for exploring Gaia catalogues in real time.

## Gaia credit and licence

**Gaia data are licensed [CC BY-NC 3.0 IGO](https://www.cosmos.esa.int/web/gaia-users/license): non-commercial use, with credit.** ESA asks you to [request permission first](https://www.cosmos.esa.int/web/esdc/terms-and-conditions) for any use that directly or indirectly earns money. This applies to what you make with the data, not to Almagest itself.

If you publish something made with Gaia data, credit it as ESA/Gaia/DPAC, and use ESA's acknowledgement:

> This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.

## Credit for the dust map and the cloud list

- 3D dust map: [Edenhofer et al. (2024)](https://arxiv.org/abs/2308.01295), [data on Zenodo](https://doi.org/10.5281/zenodo.10658339), CC BY 4.0. Credit the authors if you publish an image made with it.
- Cloud positions and distances: [Zucker et al. (2020)](https://arxiv.org/abs/2001.00591), table A.1. The box sizes are our choice.

## Licence

Almagest is GPL-3.0-or-later. The CIE 1931 table comes from [colour-science](https://www.colour-science.org/) (BSD-3-Clause). The zip includes astropy, pyerfa and PyYAML under their own licences. The Gaia data in `demo/` and `tests/fixtures/` are not covered by the GPL, but by the Gaia licence above; they are not part of the zip.
