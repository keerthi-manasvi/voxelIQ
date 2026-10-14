#!/usr/init/env python3
"""Export global instances (r3d_global_aggregation.py output) to per-object and combined PLY files."""
import argparse
import re
import zlib
from pathlib import Path

import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--global-dir", type=Path, default=Path("out_room2/global_output"))
a = ap.parse_args()

out = a.global_dir / "ply"
out.mkdir(parents=True, exist_ok=True)
files = sorted((a.global_dir / "global_instances").glob("global_*.npz"))
if not files:
    raise SystemExit(f"No global NPZ files found in {a.global_dir / 'global_instances'}")

all_pts, all_cols = [], []
for path in files:
    try:
        with np.load(path, allow_pickle=False) as d:
            pts, label = d["points_world"], str(d["label"])
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0 or not np.isfinite(pts).all():
            raise ValueError("invalid point cloud")
        
        # Stable per-label colour (zlib.crc32 is deterministic across runs).
        rgb = (np.random.default_rng(zlib.crc32(label.encode())).uniform(0.2, 0.95, 3) * 255).astype(np.uint8)
        cols = np.tile(rgb, (len(pts), 1))
        
        # Export individual object PLY
        name = f"{path.stem}_{re.sub(r'[^A-Za-z0-9_-]+', '_', label)}.ply"
        trimesh.PointCloud(pts, colors=cols).export(out / name)
        
        # Append to global room collection lists
        all_pts.append(pts)
        all_cols.append(cols)
        
        print(f"Exported {name}: {len(pts)} points")
    except Exception as exc:
        print(f"Skipping {path.name}: {exc}")

# Export combined room file if points were successfully gathered
if all_pts:
    combined_file = out / "all_global_objects.ply"
    trimesh.PointCloud(np.vstack(all_pts), colors=np.vstack(all_cols)).export(combined_file)
    print(f"\nExported {len(all_pts)} objects + all_global_objects.ply "
          f"({sum(map(len, all_pts))} points) to {combined_file}")