# SPDX-License-Identifier: GPL-3.0-or-later
"""Parsing, astrometry, photometry and colour. NumPy and astropy only: no bpy."""


class AlmagestError(Exception):
    """A problem the user can act on. The message is shown as is."""


class Cancelled(Exception):
    """The user cancelled the job."""
