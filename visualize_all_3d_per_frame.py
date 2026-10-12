#!/usr/bin/env python3
"""Per-frame 3D scatter plots of all detected instances (from r3d_detect_segment.py)."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MAX_POINTS = 5000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate per-frame 3D scatter plots showing all detected instances together."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("out_room1/output"),
        help="Pipeline output directory containing instances/",
    )
    return parser.parse_args()


def read_label(path: Path) -> str:
    with np.load(path, allow_pickle=True) as data:
        return str(data["label"]).strip() if "label" in data.files else "object"


def main():
    args = parse_args()
    instances_dir = args.output_dir / "instances"
    vis_dir = args.output_dir / "visualizations_3d_per_frame"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_instances = sorted(instances_dir.glob("frame_*_inst_*.npz"))
    if not all_instances:
        print(f"No instance files found in {instances_dir}")
        return

    # Group instance files by frame prefix (e.g. 'frame_000139')
    frame_groups = {}
    for inst_path in all_instances:
        frame_groups.setdefault(inst_path.name.split("_inst_")[0], []).append(inst_path)

    print(f"Found {len(all_instances)} instance(s) across {len(frame_groups)} frame(s).")

    # One colour per label across ALL frames, so a class looks the same everywhere.
    labels = sorted({read_label(p) for p in all_instances})
    cmap = plt.get_cmap("tab20")
    label_color = {lab: cmap(i % cmap.N) for i, lab in enumerate(labels)}

    for frame_prefix, inst_files in frame_groups.items():
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection="3d")
        instance_count = 0

        for inst_path in inst_files:
            with np.load(inst_path, allow_pickle=True) as data:
                label = str(data["label"]).strip() if "label" in data.files else "object"
                score = float(data["score"]) if "score" in data.files else 1.0
                points = data["points_world"]

            if points.ndim != 2 or points.shape[1] != 3:
                continue
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) == 0:
                continue

            # Centroid from the full cloud, before downsampling.
            centroid = points.mean(axis=0)

            # Deterministic downsampling.
            if len(points) > MAX_POINTS:
                points = points[np.linspace(0, len(points) - 1, MAX_POINTS, dtype=int)]

            color = label_color[label]
            ax.scatter(*points.T, s=2, alpha=0.5, color=color, label=f"{label} ({score:.2f})")
            ax.scatter(*centroid, s=80, color=color, edgecolors="black", marker="X")
            instance_count += 1

        if instance_count == 0:
            plt.close(fig)
            continue

        ax.set_xlabel("X (world)")
        ax.set_ylabel("Y (world)")
        ax.set_zlabel("Z (world)")
        ax.set_title(f"Frame {int(frame_prefix.replace('frame_', ''))} - 3D Detected Instances")
        ax.legend(loc="upper right", frameon=True)
        ax.view_init(elev=25, azim=-60)

        # Equal scale on all axes: box aspect proportional to the data ranges.
        ax.set_box_aspect(np.ptp([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()], axis=1))

        plt.tight_layout()
        output_file = vis_dir / f"{frame_prefix}_3d.png"
        plt.savefig(output_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {output_file} ({instance_count} instances)")

    print(f"\nAll per-frame 3D plots successfully saved to: {vis_dir}")


if __name__ == "__main__":
    main()