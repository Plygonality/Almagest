"""Make almagest/core/data/clouds.csv from table A.1 of Zucker et al. 2020.

    python tools/make_clouds.py tableraw.tex

tableraw.tex is in the source of https://arxiv.org/abs/2001.00591. Each row there is one sightline
with a measured distance. Rows of one cloud are split where the distance jumps by more than 30%,
because those are separate clouds along the line of sight.
"""

import csv
import re
import sys
from pathlib import Path

import numpy as np

ROW = re.compile(r"\s*(.+?)\s*&\s*([\d.]+)\s*&\s*(-?[\d.]+)\s*&\s*\$(\d+)\^")
JUMP, MARGIN, SMALLEST = 1.3, 20, 60      # MARGIN and SMALLEST in parsec: our choice, not in the paper


def main(source):
    clouds, rows = {}, 0
    for line in Path(source).read_text().splitlines():
        if not line.strip():
            continue
        match = ROW.match(line)
        if not match:
            raise SystemExit(f"Cannot read: {line}")
        name, l, b, d = match.groups()
        clouds.setdefault(name.replace("\\", ""), []).append((float(d), float(l), float(b)))
        rows += 1
    out = []
    for name, lines in clouds.items():
        lines.sort()
        groups = [[lines[0]]]
        for a, b in zip(lines, lines[1:]):
            if b[0] > a[0] * JUMP:
                groups.append([])
            groups[-1].append(b)
        for group in groups:
            d, l, b = np.array(group).T
            l, b, distance = np.radians(l), np.radians(b), float(np.median(d))
            unit = np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], 1)
            c = unit.mean(0) / np.linalg.norm(unit.mean(0))
            radius = np.arccos(np.clip(unit @ c, -1, 1)).max()
            size = max(SMALLEST, 2 * (distance * np.sin(radius) + MARGIN))
            out.append([name, len(group), round(np.degrees(np.arctan2(c[1], c[0])) % 360, 2),
                        round(np.degrees(np.arcsin(c[2])), 2), round(distance), int(d.min()), int(d.max()),
                        int(-(-size // 10) * 10)])
    out.sort(key=lambda r: (r[0].lower(), r[4]))
    target = Path(__file__).resolve().parents[1] / "almagest" / "core" / "data" / "clouds.csv"
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "sightlines", "l", "b", "distance", "nearest", "farthest", "size"])
        w.writerows(out)
    print(f"{rows} sightlines, {sum(r[1] for r in out)} used, {len(out)} clouds")


main(sys.argv[1])
