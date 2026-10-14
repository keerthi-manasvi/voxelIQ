#!/usr/bin/env python3
"""Smear / fragmentation audit for r3d_global_aggregation.py output."""
import argparse
import collections
import glob
import statistics
import sys

import numpy as np


def caps(value):
    return {k.strip(): float(v) for k, v in (kv.split("=") for kv in value.split(",") if kv.strip())}


ap = argparse.ArgumentParser()
ap.add_argument("--global-dir", default="out_room1/global_output")
ap.add_argument("--max-extent", type=float, default=3.0, help="default cap (m, any axis)")
ap.add_argument("--extent-caps", type=caps, default="", help="e.g. 'mug=0.25,pillow=0.9'")
ap.add_argument("--top", type=int, default=25)
a = ap.parse_args()

rows = []
for p in sorted(glob.glob(f"{a.global_dir}/global_instances/global_*.npz")):
    with np.load(p) as d:
        pts = d["points_world"]
        rows.append(dict(id=p.rsplit("_", 1)[-1][:-4], label=str(d["label"]), obs=int(d["observation_count"]),
                         n=len(pts), dims=np.ptp(pts, axis=0)))
if not rows:
    sys.exit(f"no global_*.npz under {a.global_dir}/global_instances")

for r in rows:
    r["ext"] = float(r["dims"].max())
    r["over"] = r["ext"] > a.extent_caps.get(r["label"], a.max_extent)

print(f"{'id':>5} {'label':<18}{'obs':>4}{'pts':>7}  extent(x,y,z) m   flag")
for r in sorted(rows, key=lambda r: -r["ext"])[: a.top]:
    flag = "OVERSIZE" if r["over"] else ("single-view" if r["obs"] == 1 else "")
    print(f"{r['id']:>5} {r['label']:<18}{r['obs']:>4}{r['n']:>7}  {np.round(r['dims'], 2)}   {flag}")

by = collections.defaultdict(list)
for r in rows:
    by[r["label"]].append(r)
print(f"\n{'label':<18}{'globals':>8}{'obs=1':>7}{'obs=1 %':>9}{'median obs':>11}{'max extent':>11}")
for lab, rs in sorted(by.items()):
    s = sum(r["obs"] == 1 for r in rs)
    print(f"{lab:<18}{len(rs):>8}{s:>7}{100 * s / len(rs):>8.0f}%{statistics.median(r['obs'] for r in rs):>11.1f}"
          f"{max(r['ext'] for r in rs):>10.2f}m")

bad = sum(r["over"] for r in rows)
print(f"\n{len(rows)} globals, {sum(r['obs'] == 1 for r in rows)} single-view, {bad} oversize")
sys.exit(1 if bad else 0)