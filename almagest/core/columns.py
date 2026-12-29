# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit Gaia column maps and release detection.

Names checked against the gaia_source tables of the official data models:
DR3 https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
DR4 https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
"""

from . import AlmagestError

DR3 = "DR3"
DR4 = "DR4"
UNKNOWN = "UNKNOWN"

# role: (label, unit the core works in, or None for unitless or unconverted)
ROLES = {
    "source_id": ("Source ID", None),
    "ra": ("Right ascension", "deg"),
    "dec": ("Declination", "deg"),
    "parallax": ("Parallax", "mas"),
    "parallax_error": ("Parallax error", "mas"),
    "parallax_bias": ("Parallax bias", "mas"),
    "distance": ("Catalogue distance", "pc"),
    "g_mag": ("G magnitude", None),
    "bp_rp": ("BP-RP colour", None),
    "teff": ("Temperature", "K"),
    "logg": ("Surface gravity", None),
    "mh": ("Metallicity", None),
    "ag": ("G extinction", None),
    "ebpminrp": ("BP-RP reddening", None),
    "ruwe": ("RUWE", None),
    "ref_epoch": ("Reference epoch", "yr"),
    "astrometry_origin": ("Astrometry origin", None),
    "ap_origin": ("Parameter origin", None),
    "flags_esphs": ("ESP-HS flag", None),
}
TEXT_ROLES = {"astrometry_origin", "ap_origin", "flags_esphs"}

_COMMON = {
    "source_id": "source_id",
    "ra": "ra",
    "dec": "dec",
    "parallax": "parallax",
    "parallax_error": "parallax_error",
    "distance": "distance_gspphot",
    "g_mag": "phot_g_mean_mag",
    "bp_rp": "bp_rp",
    "ruwe": "ruwe",
    "ref_epoch": "ref_epoch",
}
COLUMN_MAPS = {
    DR3: _COMMON | {
        "teff": "teff_gspphot",
        "logg": "logg_gspphot",
        "mh": "mh_gspphot",
        "ag": "ag_gspphot",
        "ebpminrp": "ebpminrp_gspphot",
    },
    DR4: _COMMON | {
        "parallax_bias": "tentative_parallax_bias",
        "teff": "teff",
        "logg": "logg",
        "mh": "mh",
        "ag": "ag",
        "ebpminrp": "ebpminrp",
        "astrometry_origin": "astrometry_origin",
        "ap_origin": "ap_origin",
        # From gaiadr4.ap_hot, not gaia_source: the "Copy ADQL" query joins it.
        "flags_esphs": "flags_esphs",
    },
}
COLUMN_MAPS[UNKNOWN] = dict(_COMMON)

_ONLY_DR3 = {"teff_gspphot", "logg_gspphot", "mh_gspphot", "ag_gspphot", "ebpminrp_gspphot"}
_ONLY_DR4 = {"tentative_parallax_bias", "teff", "ag", "ebpminrp", "astrometry_origin",
             "ap_origin", "extinction_origin"}
# ref_epoch of gaia_source, used only when no column name decides.
_EPOCHS = {2016.0: DR3, 2017.5: DR4}


def detect_release(names, ref_epoch=None):
    """Return ``(release, reason)``. Never guesses: conflicts give UNKNOWN."""
    lower = {n.lower() for n in names}
    dr3, dr4 = sorted(lower & _ONLY_DR3), sorted(lower & _ONLY_DR4)
    if dr3 and dr4:
        return UNKNOWN, f"has both DR3 ({dr3[0]}) and DR4 ({dr4[0]}) columns"
    if dr4:
        return DR4, f"has the DR4 column {dr4[0]}"
    if dr3:
        return DR3, f"has the DR3 column {dr3[0]}"
    if ref_epoch in _EPOCHS:
        return _EPOCHS[ref_epoch], f"reference epoch is {ref_epoch}"
    return UNKNOWN, "no column or epoch is specific to one release"


def build_mapping(names, release, overrides=None):
    """Map each role to the file's own spelling of its column.

    ``overrides`` maps roles to column names; an empty string unmaps the role.
    """
    by_lower = {}
    for name in names:
        by_lower.setdefault(name.lower(), name)
    mapping = {role: by_lower[col] for role, col in COLUMN_MAPS[release].items() if col in by_lower}
    for role, column in (overrides or {}).items():
        if role not in ROLES:
            raise AlmagestError(f"Unknown column role '{role}'.")
        if not column:
            mapping.pop(role, None)
        elif column in names:
            mapping[role] = column
        else:
            raise AlmagestError(f"Column '{column}', chosen for {ROLES[role][0]}, is not in the file.")
    return mapping


def check_required(mapping, release, snr_min):
    """Raise an error naming every missing required column."""
    expected = COLUMN_MAPS[release]
    missing = [expected[r] for r in ("ra", "dec") if r not in mapping]
    if "parallax" not in mapping and "distance" not in mapping:
        missing.append("parallax (or a distance column)")
    if missing:
        raise AlmagestError("Missing required column(s): " + ", ".join(missing)
                            + ". Choose them by hand if the file uses other names.")
    if "parallax" in mapping and "parallax_error" not in mapping and snr_min > 0:
        raise AlmagestError("Missing column: parallax_error. It is needed for the parallax S/N limit. "
                            "Set the limit to 0 to import without this quality check.")
