#!/usr/bin/env python3
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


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
        frame_prefix = inst_path.name.split("_inst_")[0]
        frame_groups.setdefault(frame_prefix, []).append(inst_path)

    print(f"Found {len(all_instances)} instance(s) across {len(frame_groups)} frame(s).")

    colors = [
        "red",
        "green",
        "blue",
        "orange",
        "purple",
        "cyan",
        "magenta",
        "brown",
        "teal",
        "olive",
    ]

    for frame_prefix, inst_files in frame_groups.items():
        frame_idx_str = frame_prefix.replace("frame_", "")
        
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection="3d")

        instance_count = 0

        for i, inst_path in enumerate(inst_files):
            with np.load(inst_path, allow_pickle=True) as data:
                label = str(data["label"]).strip() if "label" in data else "object"
                score = float(data["score"]) if "score" in data else 1.0
                points = data["points_world"]

            if points.ndim != 2 or points.shape[1] != 3:
                continue

            # Keep finite 3D coordinates
            valid = np.isfinite(points).all(axis=1)
            points = points[valid]

            if len(points) == 0:
                continue

            # Downsample points for clear visualization speed
            max_points = 5000
            if len(points) > max_points:
                indices = np.random.choice(len(points), max_points, replace=False)
                points = points[indices]

            color = colors[i % len(colors)]

            # Scatter plot object point cloud
            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=2,
                alpha=0.5,
                c=color,
                label=f"{label} ({score:.2f})",
            )

            # Calculate and plot centroid marker
            centroid = points.mean(axis=0)
            ax.scatter(
                centroid[0],
                centroid[1],
                centroid[2],
                s=80,
                c=color,
                edgecolors="black",
                marker="X",
            )

            instance_count += 1

        if instance_count == 0:
            plt.close()
            continue

        ax.set_xlabel("X (world)")
        ax.set_ylabel("Y (world)")
        ax.set_zlabel("Z (world)")
        ax.set_title(f"Frame {int(frame_idx_str)} - 3D Detected Instances")

        ax.legend(loc="upper right", frameon=True)
        ax.view_init(elev=25, azim=-60)

        plt.tight_layout()

        # Save plot for this frame
        output_file = vis_dir / f"{frame_prefix}_3d.png"
        plt.savefig(output_file, dpi=200, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_file} ({instance_count} instances)")

    print(f"\nAll per-frame 3D plots successfully saved to: {vis_dir}")


if __name__ == "__main__":
    main()