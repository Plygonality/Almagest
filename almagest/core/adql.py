# SPDX-License-Identifier: GPL-3.0-or-later
"""Archive query text for the "Copy ADQL" button. Nothing here uses the network."""

from . import AlmagestError
from .columns import COLUMN_MAPS, DR3, DR4

_TABLES = {DR3: "gaiadr3.gaia_source", DR4: "gaiadr4.gaia_source"}


def build_query(release, g_limit, snr_min, check_known_issue=False):
    """Query with the columns Almagest uses, a G limit and a parallax S/N limit.

    ``check_known_issue`` (DR4) joins ap_hot to mark the sources with wrong
    astrophysical parameters: https://www.cosmos.esa.int/web/gaia/dr4-known-issues
    """
    if release not in _TABLES:
        raise AlmagestError("Choose DR3 or DR4 for the query.")
    names = [c for c in COLUMN_MAPS[release].values() if c != "flags_esphs"]
    select = ",\n  ".join("gs." + c for c in names)
    source = f"{_TABLES[release]} AS gs"
    if check_known_issue and release == DR4:
        select += ",\n  hs.flags_esphs"
        source += "\n  LEFT JOIN gaiadr4.ap_hot AS hs ON hs.source_id = gs.source_id"
    where = [f"gs.phot_g_mean_mag <= {float(g_limit):g}"]
    if snr_min > 0:
        where.append(f"gs.parallax_over_error >= {float(snr_min):g}")
    return f"SELECT\n  {select}\nFROM {source}\nWHERE " + "\n  AND ".join(where) + "\n"
