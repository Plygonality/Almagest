# SPDX-License-Identifier: GPL-3.0-or-later
"""Create the star object. Main thread only."""

import bpy
import numpy as np

from ..core import AlmagestError, report, source_id
from . import nodes_stars

_SETTER = {"FLOAT": "value", "INT": "value", "INT8": "value", "FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color"}
_DTYPE = {"INT": np.int32, "INT8": np.int8}


def attributes(arrays):
    """``{attribute name: (type, array)}`` for every star attribute."""
    high, low = source_id.split(arrays["source_id"])
    colour = np.ones((len(high), 4))
    colour[:, :3] = arrays["colour"]
    return {
        "position": ("FLOAT_VECTOR", arrays["position"]),
        "alm_color": ("FLOAT_COLOR", colour),
        "alm_teff": ("FLOAT", arrays["teff"]),
        "alm_g_mag": ("FLOAT", arrays["g_mag"]),
        "alm_abs_mag": ("FLOAT", arrays["abs_mag"]),
        "alm_luminosity": ("FLOAT", arrays["luminosity"]),
        "alm_distance": ("FLOAT", arrays["distance"]),
        "alm_parallax_snr": ("FLOAT", arrays["parallax_snr"]),
        "alm_ruwe": ("FLOAT", arrays["ruwe"]),
        "alm_flags": ("INT", arrays["flags"]),
        "alm_distance_method": ("INT8", arrays["distance_method"]),
        "alm_teff_source": ("INT8", arrays["teff_source"]),
        "alm_source_id_high": ("INT", high),
        "alm_source_id_low": ("INT", low),
    }


def _write(cloud, name, kind, values):
    layer = cloud.attributes.get(name) or cloud.attributes.new(name, kind, "POINT")
    # The only place where float64 becomes float32.
    flat = np.ascontiguousarray(values, dtype=_DTYPE.get(kind, np.float32)).ravel()
    layer.data.foreach_set(_SETTER[kind], flat)


def read_source_ids(cloud):
    """Rebuild the int64 source_id of every point; -1 where it was missing."""
    parts = []
    for name in ("alm_source_id_high", "alm_source_id_low"):
        values = np.empty(len(cloud.points), np.int32)
        cloud.attributes[name].data.foreach_get("value", values)
        parts.append(values)
    return source_id.join(*parts)


def create(context, stars, name):
    """Build the object, its modifier, material and report, or nothing at all."""
    rep = stars.report
    count = rep["rows"]["imported"]
    if not count:
        why = "; ".join(f"{n} {reason}" for reason, n in rep["excluded"].items())
        raise AlmagestError(f"No stars left to import. All {rep['rows']['read']} rows were excluded: {why}.")
    created = []
    try:
        cloud = bpy.data.pointclouds.new(name)
        created.append((bpy.data.pointclouds, cloud))
        cloud.resize(count)
        for attribute, (kind, values) in attributes(stars.arrays).items():
            _write(cloud, attribute, kind, values)
        _write(cloud, "radius", "FLOAT", np.full(count, 0.05))
        obj = bpy.data.objects.new(name, cloud)
        created.append((bpy.data.objects, obj))
        obj["alm_type"] = "gaia"
        obj["alm_frame"] = rep["frame"]
        obj["alm_units_per_parsec"] = rep["units_per_parsec"]
        obj["alm_release"] = rep["release"]
        obj["alm_ref_epoch"] = ", ".join(rep["ref_epoch"])
        obj["alm_farthest"] = float(np.linalg.norm(stars.arrays["position"], axis=1).max())
        obj["alm_report"] = report.to_json(rep)
        text = bpy.data.texts.new(f"Almagest Report {name}")
        created.append((bpy.data.texts, text))
        text.write(report.to_text(rep))
        material = nodes_stars.ensure_material(created)
        cloud.materials.append(material)
        group = nodes_stars.ensure_group(material, created)
        nodes_stars.add_modifier(obj, group, rep["units_per_parsec"])
        context.collection.objects.link(obj)
    except BaseException:
        for collection, block in reversed(created):
            collection.remove(block)
        raise
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj
