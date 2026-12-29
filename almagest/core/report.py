# SPDX-License-Identifier: GPL-3.0-or-later
"""Import report. Row totals must reconcile exactly, or the import fails."""

import json

from . import AlmagestError

REPORT_VERSION = 1


def new_report(**info):
    return {"report_version": REPORT_VERSION, **info, "rows": {}, "excluded": {}, "distance_method": {},
            "temperature_source": {}, "flags": {}, "fallback_reason": {}, "warnings": []}


def reconcile(report):
    """Raise unless every row is accounted for exactly once."""
    rows = report["rows"]
    excluded = sum(report["excluded"].values())
    problems = []
    if rows["read"] != rows["imported"] + excluded:
        problems.append(f"{rows['read']} read != {rows['imported']} imported + {excluded} excluded")
    if rows["excluded"] != excluded:
        problems.append("the exclusion reasons do not add up to the excluded total")
    for key in ("distance_method", "temperature_source"):
        if sum(report[key].values()) != rows["imported"]:
            problems.append(f"{key} does not add up to the imported total")
    if problems:
        raise AlmagestError("Internal error: the import report does not reconcile: " + "; ".join(problems))


def to_json(report):
    return json.dumps(report, indent=2, ensure_ascii=False)


# Counted sections: (key, title, note)
SECTIONS = (
    ("excluded", "Excluded, by reason", "one reason per row"),
    ("distance_method", "Distance", ""),
    ("fallback_reason", "Catalogue distance used because", ""),
    ("temperature_source", "Temperature", ""),
    ("flags", "Assumptions and data notes, imported stars", "a star can have several"),
)


def to_text(report):
    r = dict(report)
    if isinstance(r.get("ref_epoch"), dict):
        r["ref_epoch"] = ", ".join(f"{epoch} ({n:,} stars)" for epoch, n in r["ref_epoch"].items())
    lines = ["ALMAGEST IMPORT REPORT", "=" * 22, ""]
    for label, key in (("File", "file"), ("Format", "format"), ("Release", "release"),
                       ("Release detected from", "release_reason"), ("Frame", "frame"),
                       ("Reference epoch", "ref_epoch"), ("Units per parsec", "units_per_parsec"),
                       ("Parallax S/N limit", "snr_min"), ("Parallax correction", "parallax_correction"),
                       ("Extinction correction", "extinction_correction"),
                       ("Distance fallback", "distance_fallback")):
        if key in r:
            lines.append(f"{label + ':':<24}{r[key]}")
    lines += ["", "Columns used"]
    lines += [f"  {role:<20}{name}" for role, name in r.get("mapping", {}).items()]

    def section(title, counts, note=""):
        lines.extend(["", title + (f" ({note})" if note else "")])
        lines.extend([f"  {n:>12,}  {label}" for label, n in counts.items()] or ["             none"])

    lines += ["", "Rows", f"  {r['rows']['read']:>12,}  read", f"  {r['rows']['imported']:>12,}  imported",
              f"  {r['rows']['excluded']:>12,}  excluded"]
    for key, title, note in SECTIONS:
        section(title, r[key], note)
    if r["warnings"]:
        lines += ["", "Warnings"] + [f"  - {w}" for w in r["warnings"]]
    lines += ["", "Luminosity is relative, G band, not bolometric.", ""]
    return "\n".join(lines)
