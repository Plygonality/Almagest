# SPDX-License-Identifier: GPL-3.0-or-later
from . import ops_gaia, panels


def register():
    ops_gaia.register()
    panels.register()


def unregister():
    panels.unregister()
    ops_gaia.unregister()
