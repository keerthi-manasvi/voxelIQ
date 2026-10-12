#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser(description="Batch 2D visualization for all processed frames.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("out_room1/output"),
        help="Pipeline output directory containing instances/",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("out_room1/keyframe_images"),
        help="Directory containing original keyframe RGB images",
    )
    return parser.parse_args()


def find_image_file(images_dir: Path, frame_str: str) -> Path:
    candidates = [
        images_dir / f"keyframe_{frame_str}.jpg",
        images_dir / f"keyframe_{frame_str}.png",
        images_dir / f"frame_{frame_str}.jpg",
        images_dir / f"frame_{frame_str}.png",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    matches = list(images_dir.glob(f"*{frame_str}*.[jp][pn]g"))
    if matches:
        return matches[0]
    return None


def main():
    args = parse_args()
    instances_dir = args.output_dir / "instances"
    vis_dir = args.output_dir / "visualizations_2d"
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
        (255, 0, 0, 100),    # Red
        (0, 255, 0, 100),    # Green
        (0, 128, 255, 100),  # Blue
        (255, 255, 0, 100),  # Yellow
        (255, 0, 255, 100),  # Magenta
        (0, 255, 255, 100),  # Cyan
    ]

    for frame_prefix, inst_files in frame_groups.items():
        frame_idx = frame_prefix.replace("frame_", "")
        img_path = find_image_file(args.images_dir, frame_idx)

        if not img_path:
            print(f"Skipping {frame_prefix}: RGB image not found in {args.images_dir}")
            continue

        image = Image.open(img_path).convert("RGB")

        for i, inst_path in enumerate(inst_files):
            with np.load(inst_path, allow_pickle=True) as data:
                label = str(data["label"]).strip() if "label" in data else "object"
                score = float(data["score"]) if "score" in data else 1.0
                box = data["bounding_box"] if "bounding_box" in data else data["box"]
                mask = data["segmentation_mask"] if "segmentation_mask" in data else data["mask"]
                mask = mask.astype(bool)

            color = colors[i % len(colors)]
            fill_color = color
            outline_color = color[:3] + (255,)

            # Draw Mask
            if mask.shape == (image.height, image.width):
                overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
                overlay_pixels = np.array(overlay)
                overlay_pixels[mask] = fill_color
                overlay = Image.fromarray(overlay_pixels, mode="RGBA")
                image = Image.alpha_composite(image.convert("RGBA"), overlay)

            draw = ImageDraw.Draw(image, "RGBA")

            # Draw Bounding Box
            x0, y0, x1, y1 = [float(v) for v in box]
            draw.rectangle([x0, y0, x1, y1], outline=outline_color, width=4)

            # Draw Label Box
            text = f"{label} ({score:.2f})"
            text_x, text_y = max(0, int(x0)), max(0, int(y0) - 25)
            bbox = draw.textbbox((text_x, text_y), text)
            draw.rectangle(bbox, fill=(0, 0, 0, 180))
            draw.text((text_x, text_y), text, fill=(255, 255, 255, 255))

        out_file = vis_dir / f"{frame_prefix}_vis.jpg"
        image.convert("RGB").save(out_file, quality=95)
        print(f"Saved: {out_file}")

    print(f"\nAll 2D visualizations saved to {vis_dir}")


if __name__ == "__main__":
    main()