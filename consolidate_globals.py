#!/usr/bin/env python3
"""Consolidate global instances after r3d_global_aggregation.py.

Merges
  (a) different-label globals that are the same surface (BOTH directional 3D overlaps high,
      e.g. bed/blanket, door/cupboard) -- nested objects (pillow on bed) overlap one way only and are kept;
  (b) same-label globals the greedy aggregator left apart because of observation order.
Output has the aggregator's layout (+ alt_labels / alt_counts), so audit/export/visualise scripts still work.
"""
import argparse
import collections
import glob
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

MAX_PTS = 50_000


def caps(value):
    return {k.strip(): float(v) for k, v in (kv.split("=") for kv in value.split(",") if kv.strip())}


ap = argparse.ArgumentParser()
ap.add_argument("--global-dir", type=Path, default=Path("out_room2/global_try2"))
ap.add_argument("--output-dir", type=Path, default=Path("out_room2/global_final"))
ap.add_argument("--distance-thresh", type=float, default=0.05)
ap.add_argument("--mutual-overlap", type=float, default=0.70, help="cross-label: min of the two directional overlaps")
ap.add_argument("--clip-sim-thresh", type=float, default=0.60, help="same-label pairs")
ap.add_argument("--spatial-overlap-thresh", type=float, default=0.60, help="same-label pairs (smaller within larger)")
ap.add_argument("--prefer", default="", help="labels that win a cross-label merge, in priority order, e.g. 'bed,door'")
ap.add_argument("--extent-caps", type=caps, default="", help="e.g. 'power adapter=0.25,chair=1.0'")
ap.add_argument("--max-extent", type=float, default=3.0)
ap.add_argument("--drop-oversize", action="store_true", help="drop globals larger than their cap")
ap.add_argument("--sample", type=int, default=10000, help="points per cloud used for overlap tests")
ap.add_argument("--dry-run", action="store_true", help="report decisions, write nothing")
a = ap.parse_args()
prefer = [x.strip() for x in a.prefer.split(",") if x.strip()]
r = a.distance_thresh

G = []
for p in sorted(glob.glob(f"{a.global_dir}/global_instances/global_*.npz")):
    with np.load(p) as d:
        n = int(d["observation_count"])
        G.append(dict(id=p.rsplit("_", 1)[-1][:-4], label=str(d["label"]), pts=d["points_world"], n=n,
                      emb=d["clip_embedding"].astype(np.float64), score=float(d["mean_score"]) * n,
                      src=[str(s) for s in d["source_files"]]))
if not G:
    raise SystemExit(f"no global_*.npz under {a.global_dir}/global_instances")

S = [g["pts"][np.linspace(0, len(g["pts"]) - 1, min(len(g["pts"]), a.sample), dtype=int)] for g in G]
trees = [cKDTree(s) for s in S]
lo, hi = np.array([s.min(0) for s in S]), np.array([s.max(0) for s in S])


def overlap(i, j):
    """Fraction of cloud i within r of cloud j."""
    return float(np.isfinite(trees[j].query(S[i], distance_upper_bound=r)[0]).mean())


parent = list(range(len(G)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for i, j in itertools.combinations(range(len(G)), 2):
    if (lo[i] > hi[j] + r).any() or (lo[j] > hi[i] + r).any():
        continue
    oij, oji = overlap(i, j), overlap(j, i)
    if G[i]["label"] == G[j]["label"]:
        ov = oij if len(G[i]["pts"]) <= len(G[j]["pts"]) else oji      # smaller within larger
        sim = float(G[i]["emb"] @ G[j]["emb"])
        ok, why = ov >= a.spatial_overlap_thresh and sim > a.clip_sim_thresh, f"same-label overlap={ov:.2f} clip={sim:.2f}"
    else:
        ok, why = min(oij, oji) >= a.mutual_overlap, f"cross-label {oij:.2f}/{oji:.2f}"
    if ok or max(oij, oji) >= 0.3:
        print(f"{'MERGE' if ok else 'keep ':5} {G[i]['label']}({G[i]['id']}) + {G[j]['label']}({G[j]['id']})  {why}")
    if ok:
        parent[find(i)] = find(j)

groups = collections.defaultdict(list)
for i in range(len(G)):
    groups[find(i)].append(i)

out = []
for members in groups.values():
    ms = sorted(members, key=lambda k: (prefer.index(G[k]["label"]) if G[k]["label"] in prefer else len(prefer), -G[k]["n"]))
    votes = collections.Counter()
    for k in members:
        votes[G[k]["label"]] += G[k]["n"]
    label = G[ms[0]]["label"]
    pts = np.vstack([G[k]["pts"] for k in members])
    if len(pts) > MAX_PTS:
        pts = pts[np.linspace(0, len(pts) - 1, MAX_PTS, dtype=int)]
    n = sum(G[k]["n"] for k in members)
    emb = sum(G[k]["emb"] * G[k]["n"] for k in members)
    alt = [(l, c) for l, c in votes.most_common() if l != label]
    out.append(dict(label=label, pts=pts, n=n, emb=(emb / np.linalg.norm(emb)).astype(np.float32),
                    score=sum(G[k]["score"] for k in members) / n, src=sum((G[k]["src"] for k in members), []),
                    alt=alt, ids=[G[k]["id"] for k in members]))
    if len(members) > 1:
        print(f"  -> {label}  <= {[(G[k]['label'], G[k]['id'], G[k]['n']) for k in members]}")

for o in out:
    o["ext"] = float(np.ptp(o["pts"], axis=0).max())
    o["over"] = o["ext"] > a.extent_caps.get(o["label"], a.max_extent)
    if o["over"]:
        print(f"OVERSIZE {o['label']} {o['ids']} extent={o['ext']:.2f} m -> {'dropped' if a.drop_oversize else 'kept (use --drop-oversize)'}")
final = [o for o in out if not (o["over"] and a.drop_oversize)]
print(f"\n{len(G)} globals -> {len(final)} after consolidation")
if a.dry_run:
    raise SystemExit(0)

gdir = a.output_dir / "global_instances"
gdir.mkdir(parents=True, exist_ok=True)
for stale in gdir.glob("global_*.npz"):
    stale.unlink()
lines = []
for gid, o in enumerate(sorted(final, key=lambda o: -o["n"])):
    name = f"global_{gid:05d}.npz"
    np.savez_compressed(gdir / name, label=np.array(o["label"]), points_world=o["pts"].astype(np.float32),
                        clip_embedding=o["emb"], observation_count=np.int64(o["n"]), mean_score=np.float32(o["score"]),
                        source_files=np.array(o["src"]), alt_labels=np.array([l for l, _ in o["alt"]], dtype=str),
                        alt_counts=np.array([c for _, c in o["alt"]], dtype=np.int64))
    lines.append(json.dumps(dict(global_id=gid, label=o["label"], num_points=len(o["pts"]), centroid=o["pts"].mean(0).tolist(),
                                 observation_count=o["n"], mean_score=o["score"], source_files=o["src"],
                                 npz_path=f"global_instances/{name}", alt_labels=[l for l, _ in o["alt"]],
                                 merged_from=o["ids"])) + "\n")
(a.output_dir / "global_manifest.jsonl").write_text("".join(lines))
print(f"wrote {len(lines)} globals to {a.output_dir}")