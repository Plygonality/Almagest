# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn mapped catalogue columns into star arrays and a reconciled report."""

import os
from dataclasses import dataclass, field

import numpy as np

from . import AlmagestError, Cancelled, astrometry, catalog_io, colour, columns, photometry, report

# Bits of the alm_flags attribute.
BIAS_NULL = 1 << 0
EXTINCTION_ZERO = 1 << 1
REDDENING_ZERO = 1 << 2
FEH_SOLAR = 1 << 3
CLASS_DWARF = 1 << 4
NO_G_MAG = 1 << 5
NO_SOURCE_ID = 1 << 6
NO_SNR = 1 << 7
AP_SUSPECT = 1 << 8
AP_WRONG = 1 << 9
DUPLICATE = 1 << 10
NO_COLOUR = 1 << 11
COLOUR_RANGE = 1 << 12
BAD_TEFF = 1 << 13
FLAG_LABELS = {
    BIAS_NULL: "parallax bias null, raw parallax used",
    EXTINCTION_ZERO: "extinction null, A_G = 0 assumed",
    REDDENING_ZERO: "reddening null, E(BP-RP) = 0 assumed for the temperature",
    FEH_SOLAR: "metallicity null, [Fe/H] = 0 assumed for the temperature",
    CLASS_DWARF: "surface gravity null, dwarf assumed for the temperature",
    NO_G_MAG: "no G magnitude, star has no brightness and is not visible",
    NO_SOURCE_ID: "no source_id",
    NO_SNR: "parallax S/N unknown",
    AP_SUSPECT: "DR4 temperature, gravity, metallicity or extinction possibly wrong (ESA known issue)",
    AP_WRONG: "DR4 temperature, gravity, metallicity or extinction wrong (ESA known issue)",
    DUPLICATE: "same position and distance as another imported star",
    NO_COLOUR: "neutral white: no temperature and no BP-RP",
    COLOUR_RANGE: "neutral white: no temperature, and BP-RP outside the valid range",
    BAD_TEFF: "catalogue temperature unusable, treated as null",
}

# Exclusion reasons in priority order. Each excluded row gets the first that applies.
BAD_POSITION = "no valid position"
MISSING_NSS = "no parallax: DR4 non-single star affected by the ESA known issue"
MISSING_PARALLAX = "no parallax"
BAD_ERROR = "no valid parallax error"
NOT_POSITIVE = "corrected parallax zero or negative"
LOW_SNR = "parallax S/N below the limit"
BAD_DISTANCE = "no valid catalogue distance"

FRAMES = ("ICRS", "GALACTIC")
_NSS = ("nss_acceleration_astro", "nss_two_body_orbit")


@dataclass
class Options:
    release: str = None             # None: detect
    overrides: dict = field(default_factory=dict)
    snr_min: float = 10.0
    parallax_constant: float = 0.0  # mas, only without a bias column
    distance_fallback: bool = False
    extinction_correction: bool = True
    frame: str = "ICRS"
    units_per_parsec: float = 1.0


@dataclass
class Stars:
    arrays: dict
    report: dict


def _positive(values):
    return np.isfinite(values) & (values > 0)


def process(data, options, release, mapping=None):
    """Apply the documented rules to ``{role: array}`` and return Stars."""
    if options.frame not in FRAMES:
        raise AlmagestError(f"Unknown frame '{options.frame}'.")
    if not options.units_per_parsec > 0:
        raise AlmagestError("Units per parsec must be greater than 0.")
    if not options.snr_min >= 0:
        raise AlmagestError("The parallax S/N limit cannot be negative.")
    n = len(data["ra"])
    nan = np.full(n, np.nan)
    get = lambda role: data.get(role, nan)
    flags = np.zeros(n, np.int32)
    reason = np.full(n, "", dtype=object)

    def reject(where, why):
        reason[where & (reason == "")] = why

    ra, dec = data["ra"], data["dec"]
    bad_position = ~(np.isfinite(ra) & np.isfinite(dec) & (ra >= 0) & (ra <= 360) & (np.abs(dec) <= 90))
    catalogue = get("distance")
    has_parallax = "parallax" in data
    snr = nan.copy()
    why_fallback = np.full(n, "", dtype=object)
    if has_parallax:
        corrected, method, null_bias = astrometry.correct_parallax(
            data["parallax"], data.get("parallax_bias"), options.parallax_constant)
        distance = astrometry.parallax_to_distance(corrected)
        error = get("parallax_error")
        good_error = _positive(error)
        np.divide(corrected, error, out=snr, where=good_error)
        missing = ~np.isfinite(data["parallax"])
        origin = data.get("astrometry_origin")
        if origin is not None:
            reject(missing & np.isin(origin, _NSS), MISSING_NSS)
        reject(missing, MISSING_PARALLAX)
        if options.snr_min > 0:
            reject(~good_error, BAD_ERROR)
        reject(~(corrected > 0), NOT_POSITIVE)
        if options.snr_min > 0:
            reject(~(snr >= options.snr_min), LOW_SNR)
        if options.distance_fallback:
            use = (reason != "") & _positive(catalogue)
            why_fallback[use] = reason[use]
            reason[use] = ""
            distance[use] = catalogue[use]
            method[use] = astrometry.CATALOGUE_FALLBACK
        parallax_used = method != astrometry.CATALOGUE_FALLBACK
        flags[null_bias & parallax_used] |= BIAS_NULL
    else:
        distance = catalogue.copy()
        method = np.full(n, astrometry.CATALOGUE_ONLY, np.int8)
        reject(~_positive(distance), BAD_DISTANCE)
    reason[bad_position] = BAD_POSITION      # highest priority; no fallback can repair it
    flags[~np.isfinite(snr)] |= NO_SNR

    keep = reason == ""
    order = [BAD_POSITION, MISSING_NSS, MISSING_PARALLAX, BAD_ERROR, NOT_POSITIVE, LOW_SNR, BAD_DISTANCE]
    excluded = {w: int(np.count_nonzero(reason == w)) for w in order}
    fell_back = {w: int(np.count_nonzero((why_fallback == w) & keep)) for w in order}

    # Only imported rows from here on.
    count = int(np.count_nonzero(keep))
    cut = lambda role: get(role)[keep]
    flags, method, distance, snr = flags[keep], method[keep], distance[keep], snr[keep]

    xyz = astrometry.icrs_to_xyz(ra[keep], dec[keep], distance)
    if options.frame == "GALACTIC":
        xyz = astrometry.icrs_to_galactic_xyz(xyz)

    # Brightness
    g_mag = cut("g_mag")
    if options.extinction_correction:
        a_g = cut("ag")
        null = ~np.isfinite(a_g)
        flags[null] |= EXTINCTION_ZERO
        a_g = np.where(null, 0.0, a_g)
    else:
        a_g = np.zeros(count)
    absolute = photometry.absolute_magnitude(g_mag, distance, a_g)
    luminosity = photometry.relative_luminosity(absolute)
    dark = ~np.isfinite(g_mag)
    flags[dark] |= NO_G_MAG
    luminosity[dark] = 0.0

    # Temperature: catalogue, then BP-RP, then none
    teff = cut("teff").copy()
    source = np.full(count, colour.TEFF_CATALOGUE, np.int8)
    bad = np.isfinite(teff) & ~((teff >= colour.TEFF_MIN) & (teff <= colour.TEFF_MAX))
    flags[bad] |= BAD_TEFF
    teff[bad] = np.nan
    need = ~np.isfinite(teff)
    bp_rp = cut("bp_rp")
    has_colour = need & np.isfinite(bp_rp)
    reddening, feh, logg = cut("ebpminrp"), cut("mh"), cut("logg")
    estimate = colour.teff_from_bp_rp(bp_rp - np.nan_to_num(reddening), np.nan_to_num(feh),
                                      np.nan_to_num(logg, nan=9.0) < colour.GIANT_LOGG)
    done = has_colour & np.isfinite(estimate)
    teff[done] = estimate[done]
    source[need] = colour.TEFF_NONE
    source[done] = colour.TEFF_BP_RP
    for values, bit in ((reddening, REDDENING_ZERO), (feh, FEH_SOLAR), (logg, CLASS_DWARF)):
        flags[done & ~np.isfinite(values)] |= bit
    flags[need & ~has_colour] |= NO_COLOUR
    flags[has_colour & ~done] |= COLOUR_RANGE

    # ESA known issue "IncorrectAPsinGS": ap_hot rows whose flags_esphs is not 0.
    # https://www.cosmos.esa.int/web/gaia/dr4-known-issues#IncorrectAPsinGS
    if "ap_origin" in data:
        hot = data["ap_origin"][keep] == "ap_hot"
        esphs = data["flags_esphs"][keep] if "flags_esphs" in data else np.full(count, "")
        flags[hot & (esphs == "")] |= AP_SUSPECT
        flags[hot & (esphs != "") & (esphs != "0")] |= AP_WRONG

    ids = data["source_id"][keep] if "source_id" in data else np.full(count, -1, np.int64)
    flags[ids < 0] |= NO_SOURCE_ID
    if count:
        _, inverse, copies = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
        flags[copies[inverse.ravel()] > 1] |= DUPLICATE
    known = ids[ids >= 0]
    repeated = len(known) - len(np.unique(known))

    rep = report.new_report(
        release=release, frame=options.frame, units_per_parsec=options.units_per_parsec,
        snr_min=options.snr_min if has_parallax else "not used, no parallax column",
        parallax_correction=("minus tentative_parallax_bias" if "parallax_bias" in data else
                             f"minus {options.parallax_constant} mas, user-set" if options.parallax_constant
                             else "none") if has_parallax else "not used, no parallax column",
        extinction_correction="on" if options.extinction_correction else "off",
        distance_fallback="on" if options.distance_fallback else "off",
        ref_epoch=_epochs(cut("ref_epoch")), mapping=dict(mapping or {}))
    rep["rows"] = {"read": n, "imported": count, "excluded": n - count}
    rep["excluded"] = {k: v for k, v in excluded.items() if v}
    rep["fallback_reason"] = {k: v for k, v in fell_back.items() if v}
    rep["distance_method"] = {label: int(np.count_nonzero(method == m))
                              for m, label in astrometry.METHOD_LABELS.items() if np.any(method == m)}
    rep["temperature_source"] = {label: int(np.count_nonzero(source == s))
                                 for s, label in colour.SOURCE_LABELS.items() if np.any(source == s)}
    rep["flags"] = {label: int(np.count_nonzero(flags & bit))
                    for bit, label in FLAG_LABELS.items() if np.any(flags & bit)}
    warn = rep["warnings"]
    for role, effect in (("g_mag", "Stars have no brightness and will not be visible"),
                         ("ref_epoch", "The epoch of the positions is unknown"),
                         ("source_id", "Stars cannot be traced back to the catalogue")):
        if role not in data:
            warn.append(f"No {columns.ROLES[role][0]} column. {effect}.")
    if options.parallax_constant and "parallax_bias" in data:
        warn.append("The user-set parallax constant was ignored: the file has its own bias column.")
    if options.distance_fallback and "distance" not in data:
        warn.append("Distance fallback is on, but there is no catalogue distance column.")
    if len(rep["ref_epoch"]) > 1:
        warn.append("The stars have more than one reference epoch.")
    if repeated:
        warn.append(f"{repeated} imported row(s) repeat a source_id.")
    report.reconcile(rep)

    arrays = {
        "source_id": ids, "position": xyz * options.units_per_parsec, "distance": distance,
        "distance_method": method, "parallax_snr": snr, "g_mag": g_mag, "abs_mag": absolute,
        "luminosity": luminosity, "teff": teff, "teff_source": source,
        "colour": colour.temperature_to_rgb(teff), "ruwe": cut("ruwe"), "flags": flags,
    }
    return Stars(arrays, rep)


def _epochs(values):
    known, counts = np.unique(values[np.isfinite(values)], return_counts=True)
    out = {f"J{e:g}": int(c) for e, c in zip(known, counts)}
    unknown = len(values) - int(counts.sum())
    if unknown:
        out["unknown"] = unknown
    return out


def import_catalogue(path, options, progress=lambda f, text: None, cancelled=lambda: False):
    """Read and process a file. Safe to run in a worker thread."""
    progress(0.0, "Reading header")
    info = catalog_io.inspect(path)
    found, why = columns.detect_release(info.names, info.ref_epoch)
    release = options.release or found
    mapping = columns.build_mapping(info.names, release, options.overrides)
    columns.check_required(mapping, release, options.snr_min)
    data = catalog_io.load(info, mapping, lambda f: progress(0.8 * f, "Reading table"), cancelled)
    if cancelled():
        raise Cancelled()
    progress(0.8, "Computing stars")
    stars = process(data, options, release, mapping)
    if cancelled():
        raise Cancelled()
    rep = stars.report
    rep.update(file=os.path.basename(path), format=info.kind,
               release_reason=why if release == found else f"set by the user (detected {found}: {why})")
    rep["warnings"] = info.notes + rep["warnings"]
    progress(1.0, "Done")
    return stars
