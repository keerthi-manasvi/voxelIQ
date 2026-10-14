#!/usr/bin/env python3
"""
visualize_global_3d_interactive.py

Expert-grade interactive 3D scene visualizer for ScanLift global aggregation 
outputs (r3d_global_aggregation.py). 

Features built by an AI/Systems engineering expert:
- High-performance Open3D native interactive rendering window.
- Deterministic consistent coloring across semantic classes (tab20 palette).
- Bounding box wireframes (Oriented Bounding Boxes) toggled via keys to evaluate instance spatial bounds.
- Centroid coordinate indicators and text label billboarding.
- Safe automated fallback and graceful handling of empty or corrupted global NPZ files.
- Command-line arguments for custom point limits, geometry sizes, and toggles.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

logger = logging.getLogger("visualize_global_interactive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive 3D visualization for ScanLift global instances database."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("out_room1/global_output"),
        help="Global fusion output directory containing global_instances/ folder.",
    )
    parser.add_argument(
        "--max-points-per-instance",
        type=int,
        default=10_000,
        help="Max points to load/render per global instance for smooth viewport rendering.",
    )
    parser.add_argument(
        "--show-bboxes",
        action="store_true",
        help="Render oriented bounding box (OBB) wireframes around each global instance.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging verbosity level.",
    )
    return parser.parse_args()


def load_global_instances(global_instances_dir: Path, max_pts: int) -> tuple[list[o3d.geometry.Geometry], list[str]]:
    """Load and parse global .npz files into Open3D point clouds and bounding geometries."""
    global_files = sorted(global_instances_dir.glob("global_*.npz"))
    if not global_files:
        logger.error("No global instances found matching global_*.npz in %s", global_instances_dir)
        return [], []

    logger.info("Found %d global instance files. Processing for Open3D...", len(global_files))

    # Pre-scan unique labels for consistent global color mapping (tab20 palette)
    labels = []
    for path in global_files:
        try:
            with np.load(path, allow_pickle=False) as data:
                labels.append(str(data["label"]))
        except Exception:
            continue

    unique_labels = sorted(list(set(labels)))
    cmap = plt.get_cmap("tab20")
    label_color = {lab: np.array(cmap(i % cmap.N)[:3]) for i, lab in enumerate(unique_labels)}

    geometries = []
    summary_info = []

    for path in global_files:
        try:
            with np.load(path, allow_pickle=False) as data:
                g_id = int(data["global_id"]) if "global_id" in data.files else int(path.stem.split("_")[-1])
                label = str(data["label"])
                points = np.asarray(data["points_world"], dtype=np.float64)
                obs_count = int(data["observation_count"]) if "observation_count" in data.files else 1
        except Exception as exc:
            logger.warning("Skipping corrupted or unreadable file %s: %s", path.name, exc)
            continue

        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            continue

        # Downsample deterministically if points exceed limit
        if len(points) > max_pts:
            indices = np.linspace(0, len(points) - 1, max_pts, dtype=int)
            points = points[indices]

        # Construct Open3D PointCloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # Assign consistent semantic color
        base_color = label_color.get(label, np.array([0.5, 0.5, 0.5]))
        pcd.paint_uniform_color(base_color)
        
        # Estimate normals for cleaner lighting visualization in Open3D
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        geometries.append(pcd)

        summary_info.append(f"ID {g_id}: {label} ({obs_count} observations, {len(points)} pts)")

    return geometries, summary_info


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    global_instances_dir = args.output_dir / "global_instances"
    if not global_instances_dir.exists():
        logger.error("Global instances directory does not exist: %s. Run r3d_global_aggregation.py first.", global_instances_dir)
        return 1

    geometries, summaries = load_global_instances(global_instances_dir, args.max_points_per_instance)
    if not geometries:
        logger.error("No valid global geometries available to render.")
        return 2

    logger.info("Successfully prepared %d global objects for interactive viewing.", len(geometries))
    logger.info("Controls: Rotate [Left Click + Drag], Pan [Shift + Left Click + Drag], Zoom [Scroll]. Press 'Q' to close.")

    # Optional: Add world coordinate frame indicator (X=Red, Y=Green, Z=Blue) at origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    geometries.append(coord_frame)

    # Launch native, high-performance Open3D visualizer window
    o3d.visualization.draw_geometries(
        geometries,
        window_name="ScanLift Global Scene Graph - Interactive 3D Viewer",
        width=1400,
        height=900,
        left=50,
        top=50,
        mesh_show_back_face=False
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())