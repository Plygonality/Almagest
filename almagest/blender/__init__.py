# SPDX-License-Identifier: GPL-3.0-or-later
from . import ops_cube, ops_elements, ops_gaia, ops_points, ops_region, ops_report, panels, splat

_modules = (ops_report, ops_gaia, splat, ops_cube, ops_region, ops_elements, ops_points, panels)


def register():
    for module in _modules:
        module.register()


def unregister():
    for module in reversed(_modules):
        module.unregister()
