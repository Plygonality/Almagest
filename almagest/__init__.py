# SPDX-License-Identifier: GPL-3.0-or-later
"""Almagest: Gaia and FITS importer for Blender.

bpy is only imported in register(), so almagest.core also works without Blender.
"""


def register():
    from . import blender
    blender.register()


def unregister():
    from . import blender
    blender.unregister()
