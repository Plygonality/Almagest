# Almagest: Phase 0 findings and plan

Status: **awaiting approval**. No extension code exists yet.
Checked on 2026-12-29 with official Blender 5.2.6 LTS, **Linux x64**, in a cloud container (4 CPU cores, 15 GB RAM, no GPU).
Nothing here has been run on Windows or on the RTX 4060.

## 1. Decisions needed

| # | Question | Recommendation |
|---|---|---|
| D1 | Where do Windows and GPU checks run? No computer of yours is connected to this session. | Develop and test here; you run one supplied test command on your PC at the end of Phases 2, 4 and 5. |
| D2 | The BP-RP temperature relation also needs [Fe/H] and dwarf/giant class, which the brief does not mention. | Use catalogue `mh` and `logg` if present; otherwise assume [Fe/H] = 0 and dwarf. Give each assumption its own flag and count. |
| D3 | That relation stops at BP-RP = 1.50 (dwarfs) or 1.81 (giants). Redder stars without a catalogue temperature would be white, although they are really orange or red. | Follow the brief (neutral white) and show the count prominently in the report. |
| D4 | Which platforms should the package cover? | Ship `windows-x64`. Also build `linux-x64`, used only for testing. |

## 2. Blender 5.2 findings

### PointCloud: works
- `bpy.data.pointclouds.new(name)` creates 0 points; `pc.resize(n)` sets the size. `position` then exists, but `radius` must be added.
- `attributes.new(name, type, "POINT")` plus `data.foreach_set(...)` works for FLOAT_VECTOR, FLOAT, INT, INT8 and FLOAT_COLOR.
- Writing 6 attributes for 1M points took 0.06 s. Blender writes will not be the bottleneck; CSV parsing may be.
- Positions, colours and split `source_id` values were bit-identical after save and reopen, including 2^53+1 and 2^63-1.

### OpenVDB: works, with two traps
- `import openvdb` works (library 13.0.0). `FloatGrid.copyFromArray` accepts NumPy float32, and Blender loads the resulting file with metadata and transform intact.
- **Trap 1: silent corruption.** Passing a transposed NumPy view put the bright voxel in the wrong place without an error. Always use `np.ascontiguousarray`.
- **Trap 2: silent NaN loss.** NaN voxels became background without an error. Count invalid voxels before writing.
- Big-endian arrays, FITS's native byte order, are rejected. Convert them first.
- The voxel centre is at the integer index, matching the FITS pixel-centre convention after subtracting 1.
- Random 512^3 cube: 0.35 s to copy, 1.5 s to write, 542 MB file, about 0.75 GB extra RAM. Slab writes at an offset matched at three spot-checked voxels.

### Geometry Nodes and Cycles
- **Changed API:** `modifier["Socket_2"] = x` raises `TypeError` in 5.2. Use `modifier.properties.inputs.<identifier>.value`. The value survives save and reopen.
- `Active Camera` and `Camera Info` nodes exist, so Screen mode can follow the camera without Python handlers.
- Flux when camera distance doubles (Cycles CPU, 128 samples, star at least about 16 px wide):

| Mode | Flux ratio | Expected |
|---|---|---|
| Physical falloff | 0.24997 | 0.25 |
| Screen | 0.25000 | 0.25 |

- Undo of a test operator, run in the background, removed both the object and its PointCloud data.
- `Material.use_nodes` is deprecated and expected to be removed in Blender 6.0.

### NumPy and astropy
- Bundled: **NumPy 2.3.4**, Python 3.13.13, `packaging` 25.0.

| Package | Windows wheel | Needs | Size |
|---|---|---|---|
| astropy 8.0.3 | cp311-abi3 | numpy >= 2.0, packaging >= 25.0 | 6.6 MB |
| pyerfa 2.0.1.5 | cp39-abi3 | numpy >= 1.19.3 | 0.3 MB |
| PyYAML 6.0.5 | cp313 | none | 0.2 MB |
| astropy-iers-data | pure Python | none | 2.0 MB |

- There is no cp313-specific wheel for astropy or pyerfa. Their `abi3` wheels cover Python 3.13 by design.
- NumPy and `packaging` come from Blender and will not be bundled.
- A throwaway extension with these wheels validated, built, installed and ran in a clean **Linux** profile, using Blender's NumPy. The Windows zip builds (9.1 MB) but has not been installed.
- Slab reads through `hdu.section` equalled full reads for a plain and a tile-compressed scaled cube with BLANK. Astropy refuses `memmap=True` for scaled data, so those cubes must be opened with `memmap=False` and read in sections.

## 3. Gaia findings

Checked against the archive's `tap_schema`, the data-model pages and ESA's DR4 pages.

| Purpose | DR3 | DR4 |
|---|---|---|
| Temperature | `teff_gspphot` | `teff` |
| G extinction | `ag_gspphot` | `ag` |
| BP-RP reddening | `ebpminrp_gspphot` | `ebpminrp` |
| Surface gravity | `logg_gspphot` | `logg` |
| Metallicity | `mh_gspphot` | `mh` |
| Fallback distance | `distance_gspphot` | `distance_gspphot` |
| Parallax bias | none | `tentative_parallax_bias` |
| Epoch in the Proxima row | 2016.0 | 2017.5 |

- **Sign confirmed.** ESA: "parallax - tentative_parallax_bias (note the minus sign!)".
- Rows with a parallax but null bias exist, as do rows with no parallax.
- `source_id` is unique only within one release. Never match DR3 to DR4 by it.
- **Proxima reference** (source 5853498713190525696): DR4 parallax 768.02385 mas, bias -0.06129 mas, giving 1.30194 pc. DR3 raw parallax 768.06654 mas gives 1.30197 pc.

### ESA known issues that affect the import (published 2 December 2026)
1. **About 3 million binaries have no parallax** because of a table-generation bug. The values exist in the `nss_*` tables. v1 counts these rows separately when `astrometry_origin` is present.
2. **71,213 sources have the wrong `teff`, `ag`, `ebpminrp`, `logg` and `mh`.** `gaia_source` alone cannot identify them: `ap_origin = 'ap_hot'` only marks candidates. The report will count candidates as "possibly affected". The generated ADQL will include `ap_origin`, and I will test an optional join that identifies the exact rows.
3. **118,920 close duplicate pairs remain**, some with identical astrometry. Exact duplicates will be counted, not removed.

### Temperature from colour
- Source: Mucciarelli, Bellazzini & Massari 2021, A&A 653, A90, Table 1 (arXiv:2106.03882).
- Valid (BP-RP)0: 0.39 to 1.50 for dwarfs (scatter 61 K), 0.33 to 1.81 for giants (scatter 83 K).
- Calculated effect of the D2 assumptions: wrong dwarf/giant class, up to 280 K at solar metallicity; assuming [Fe/H] = 0 for a dwarf at -1, up to 134 K, and at -2, up to 247 K.

### Blackbody colour
- Integrating the Planck spectrum with tabulated CIE 1931 functions matches all three of your reference points within 0.0005.
- Before committing the table I will record its source and licence. Fallback: the Wyman et al. 2013 analytic fit, which is within 0.0012 at those points.

### Credit
ESA's DR4 text for the README: "This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement." Data credit: ESA/Gaia/DPAC.

## 4. Name check: `almagest`

| Place | Result |
|---|---|
| Blender Extensions | Free: absent from the full listing |
| Gumroad | Search returns 0 products |
| Superhive | **Not confirmed.** The site refuses automated access (HTTP 403). A web search found no product with this name. |
| GitHub | In use by unrelated projects: `Ma1achy/Almagest` (procedural universe in the browser), `n8brooks/almagest` (solar system model), `nathanaday/almagest` (notes tool). No Blender add-on found. |
| PyPI | Taken by an unrelated package. Only matters if you publish there. |

`Ma1achy/Almagest` is the closest in subject. I see no technical conflict; the name is your decision.

## 5. ACHIRD Skywatch v0.1.3

Public and MIT-licensed under your name, so code may be reused in a GPL project with its notice kept.

| Code | Use |
|---|---|
| `adapters/fits_common.py`: `clean`, `header_subset`, `celestial_wcs`, `pixel_scale_from_wcs` | Small helpers worth adapting |
| `adapters/fits_common.py`: `open_fits` | Same handling of scaled data as found above |
| `adapters/alma.py`: `_squeeze`, `cube_from_hdu` | Axis detection is a useful reference, but it loads whole cubes and requires a spectral axis |
| `transient_hunter/known.py`, `crossmatch/` | Online Gaia DR3 lookups; not reusable for file import |

It has no DR4 support, parallax-to-distance import or slab reader. Almagest will not depend on it.

## 6. Compared with `bjoernbethge/astronomical` (v2.0.0)

Based on reading its code, not running it.

| Topic | astronomical | Almagest |
|---|---|---|
| Catalogue import | Mesh vertices from RA, Dec and an optional distance column; otherwise a unit sphere | Native PointCloud with distances from parallax |
| Gaia sample | Generated synthetic data | Real files, with DR3 and DR4 maps |
| Bias, S/N cuts, extinction | None found | Yes, flagged per star |
| Colour | Magnitude ramp | Temperature, through CIE |
| FITS cubes as VDB | None found | Yes |
| Exclusion report, tests | None found | Yes |
| Scope | Wide: galaxies, nebulae, planets, plots | Two importers |

Its manifest says GPL, but its LICENSE file is a modified "MIT License - Ethical Use". That is one more reason to copy nothing.

## 7. File layout

```
almagest/
  PLAN.md  README.md  LATER.md  LICENSE
  run_tests.py               one command: core, build, headless Blender
  almagest/                  extension source
    blender_manifest.toml  __init__.py  wheels/ (fetched, hash-pinned, not in git)
    core/
      columns.py             DR3/DR4 maps, release detection
      catalog_io.py          CSV, ECSV, VOTable, FITS tables
      astrometry.py          distance, position, frames
      photometry.py          absolute magnitude, luminosity
      colour.py              temperature, CIE, Rec.709
      source_id.py           lossless split and rebuild
      report.py              reconciled counts
      adql.py                query text
      cube_io.py  cube_process.py  cube_wcs.py
    blender/
      ops_gaia.py  ops_cube.py  panels.py  jobs.py
      pointcloud.py  nodes_stars.py  materials.py  volume.py
  tests/core/  tests/blender/  tests/fixtures/
  tools/  fetch_wheels.py  build.py  benchmark.py  inject_bugs.py
```

## 8. Design choices

- **Jobs:** worker threads run `core/` only. A modal timer reports progress and creates Blender data in one final step, which gives a single undo step and nothing to clean up after a cancel.
- **Exclusion reasons:** each row gets exactly one, by fixed priority, so totals reconcile. Fallback flags are counted separately because they can overlap.
- **Parallax S/N:** computed as corrected parallax / error, as you specified, not from `parallax_over_error`, which uses the raw parallax.
- **Colour range:** out-of-gamut colours are desaturated toward white at constant luminance rather than clipped per channel.
- **Screen mode size:** Geometry Nodes can read the lens but I found no node for render resolution. A "pixel angle" input will be set by a driver or by the operator; I will test which one updates reliably.
- **VDB cache:** `//almagest_cache/` beside a saved `.blend`; for unsaved files, a folder set in preferences and shown to the user.

## 9. Risks

| Risk | Response |
|---|---|
| Windows behaviour is unverified: wheels, paths, file locks on loaded VDBs | D1; the same test command on your PC |
| This container is temporary and pushing is forbidden | You get a git bundle at every stop |
| The Gaia archive was overloaded several times today | Tests use committed fixtures and never the network |
| 1M stars from CSV within 60 s | Read only mapped columns; profile in Phase 2, not at the end |
| Screen mode depends on one active camera | Document it; define a fallback when the scene has no camera |
| Float32 positions lose precision far from the origin | Measure and document; keep `alm_distance` as an attribute |
| Interactive undo, viewport speed and EEVEE appearance are untested here | Manual checklist for your PC |
| Benchmarks here do not represent your laptop | Label every figure with its machine; rerun on yours |

## 10. Phases and exit checks

1. **Gaia core:** all Gaia core tests pass, including Proxima and the bias sign.
2. **Gaia in Blender:** headless tests pass; you receive a render and an import report. **Stop.**
3. **Cube core:** axis, scaling, invalid-value and slab tests pass.
4. **Cubes in Blender:** bright voxel is at the right world position after loading.
5. **Finish:** four bug injections, benchmarks, packaging, README and two demo scenes. I will choose the public cube in Phase 5 and record its source and licence.

## Sources

- DR4 columns: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
- DR3 columns: https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
- Parallax bias: https://www.cosmos.esa.int/web/gaia/dr4-parallax-bias-correction
- DR4 known issues: https://www.cosmos.esa.int/web/gaia/dr4-known-issues
- DR4 credit: https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/
- Colour-temperature relation: https://arxiv.org/abs/2106.03882
- Blender modifier API: https://docs.blender.org/api/5.2/bpy.types.NodesModifier.html
