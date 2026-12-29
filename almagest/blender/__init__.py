# SPDX-License-Identifier: GPL-3.0-or-later
from . import ops_cube, ops_gaia, ops_report, panels, splat

_modules = (ops_report, ops_gaia, splat, ops_cube, panels)


def register():
    for module in _modules:
        module.register()


def unregister():
    for module in reversed(_modules):
        module.unregister()
