#!/usr/bin/env python3
"""Why did same-label globals NOT merge? Prints CLIP similarity and 3D overlap per same-label pair."""
import argparse
import glob
import itertools

import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--global-dir", default="out_room2/global_output")
ap.add_argument("--distance-thresh", type=float, default=0.05)
ap.add_argument("--clip-sim-thresh", type=float, default=0.82)
ap.add_argument("--spatial-overlap-thresh", type=float, default=0.40)
ap.add_argument("--min-overlap", type=float, default=0.05, help="hide pairs that barely touch in 3D")
a = ap.parse_args()

g = []
for p in sorted(glob.glob(f"{a.global_dir}/global_instances/global_*.npz")):
    with np.load(p) as d:
        g.append(dict(id=p.rsplit("_", 1)[-1][:-4], label=str(d["label"]), pts=d["points_world"],
                      emb=d["clip_embedding"].astype(np.float64), obs=int(d["observation_count"])))
trees = [cKDTree(x["pts"]) for x in g]

rows = []
for i, j in itertools.combinations(range(len(g)), 2):
    if g[i]["label"] != g[j]["label"]:
        continue
    s, b = (i, j) if len(g[i]["pts"]) <= len(g[j]["pts"]) else (j, i)   # same rule as the aggregator
    ov = float(np.isfinite(trees[b].query(g[s]["pts"], distance_upper_bound=a.distance_thresh)[0]).mean())
    sim = float(g[i]["emb"] @ g[j]["emb"])
    if ov < a.min_overlap:
        continue
    clip_ok, ov_ok = sim > a.clip_sim_thresh, ov >= a.spatial_overlap_thresh
    why = "would merge" if clip_ok and ov_ok else "BOTH block" if not (clip_ok or ov_ok) else \
          "CLIP blocks" if not clip_ok else "OVERLAP blocks"
    rows.append((ov, f"{g[i]['label']:<16} {g[i]['id']}(obs {g[i]['obs']:>2}) vs {g[j]['id']}(obs {g[j]['obs']:>2})  "
                     f"clip={sim:.2f}  overlap={ov:.2f}  -> {why}"))
for _, line in sorted(rows, reverse=True):
    print(line)
print(f"\n{len(rows)} same-label pairs touch in 3D (overlap >= {a.min_overlap}).")