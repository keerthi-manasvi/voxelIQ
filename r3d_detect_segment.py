#!/usr/bin/env python3
"""
r3d_detect_segment.py

Step 2 of the ConceptGraphs-style pipeline: open-vocabulary 2D detection
(Grounding DINO) + promptable segmentation (SAM 2) + CLIP embedding,
lifted into the 3D world-space point clouds produced by r3d_preprocess.py.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image

torch.set_num_threads(2)

logger = logging.getLogger("r3d_detect_segment")


@contextmanager
def on_device(model: torch.nn.Module, device: str):
    if device == "cpu":
        yield model
        return
    model.to(device)
    try:
        yield model
    finally:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def project_points_to_rgb(
    points_world: np.ndarray, cam_to_world: np.ndarray,
    fx: float, fy: float, cx: float, cy: float, img_w: int, img_h: int,
) -> Tuple[np.ndarray, np.ndarray]:
    R, t = cam_to_world[:3, :3], cam_to_world[:3, 3]
    points_cam = (points_world - t) @ R

    z = -points_cam[:, 2]
    in_front = z > 1e-6
    z_safe = np.where(in_front, z, 1.0)

    u = points_cam[:, 0] * fx / z_safe + cx
    v = cy - points_cam[:, 1] * fy / z_safe
    uv = np.stack([u, v], axis=1)

    in_bounds = in_front & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    return uv.astype(np.int32), in_bounds


def load_models(dino_model: str, sam2_model: str, clip_model: str) -> Dict[str, Any]:
    from transformers import (
        AutoProcessor,
        AutoModelForZeroShotObjectDetection,
        Sam2Model,
        Sam2Processor,
        CLIPModel,
        CLIPProcessor,
    )

    logger.info("Loading Grounding DINO: %s", dino_model)
    dino_processor = AutoProcessor.from_pretrained(dino_model)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model).eval()

    logger.info("Loading SAM 2: %s", sam2_model)
    sam2_processor = Sam2Processor.from_pretrained(sam2_model)
    sam2 = Sam2Model.from_pretrained(sam2_model).eval()

    logger.info("Loading CLIP: %s", clip_model)
    clip_processor = CLIPProcessor.from_pretrained(clip_model)
    clip = CLIPModel.from_pretrained(clip_model).eval()

    return {
        "dino_processor": dino_processor, "dino": dino,
        "sam2_processor": sam2_processor, "sam2": sam2,
        "clip_processor": clip_processor, "clip": clip,
    }


def build_dino_prompt(classes: List[str]) -> str:
    clean_classes = [c.strip().lower() for c in classes if c.strip()]
    return " . ".join(clean_classes) + " ."


def normalize_label(label: str, classes: List[str]) -> str:
    label_l = label.strip().lower()
    for c in classes:
        c_l = c.strip().lower()
        if label_l in c_l or c_l in label_l:
            return c
    lowered = [c.strip().lower() for c in classes]
    match = difflib.get_close_matches(label_l, lowered, n=1, cutoff=0.4)
    return classes[lowered.index(match[0])] if match else label


@torch.no_grad()
def detect_boxes_dino(
    models: Dict[str, Any], rgb: Image.Image, prompt: str, device: str,
    box_threshold: float, text_threshold: float, nms_threshold: float = 0.5,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    dp, dm = models["dino_processor"], models["dino"]
    with on_device(dm, device):
        inputs = dp(images=rgb, text=prompt, return_tensors="pt").to(device)
        outputs = dm(**inputs)
        
        kwargs = {"text_threshold": text_threshold, "target_sizes": [(rgb.height, rgb.width)]}
        try:
            results = dp.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_threshold, **kwargs
            )[0]
        except TypeError:
            results = dp.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_threshold, **kwargs
            )[0]

        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()

        labels = results.get("text_labels", results.get("labels", []))
        if len(labels) > 0 and isinstance(labels[0], (int, np.integer)):
            prompt_terms = [t.strip() for t in prompt.split(".") if t.strip()]
            labels = [prompt_terms[idx] if idx < len(prompt_terms) else str(idx) for idx in labels]

        # Apply Non-Maximum Suppression (NMS) to clear duplicates
        if len(boxes) > 0:
            keep = ops.nms(
                torch.from_numpy(boxes),
                torch.from_numpy(scores),
                iou_threshold=nms_threshold
            ).numpy()
            boxes = boxes[keep]
            scores = scores[keep]
            labels = [labels[i] for i in keep]

    return boxes, labels, scores


@torch.no_grad()
def segment_boxes(
    models: Dict[str, Any], rgb: Image.Image,
    boxes: np.ndarray, labels: List[str], scores: np.ndarray, device: str,
) -> List[Dict[str, Any]]:
    if len(boxes) == 0:
        return []

    sp, sm = models["sam2_processor"], models["sam2"]
    
    # Generate foreground center points for each box to strengthen prompt focus
    input_points = [[[(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]] for box in boxes]
    input_labels = [[[1]] for _ in range(len(boxes))]

    with on_device(sm, device):
        sam_inputs = sp(
            images=rgb,
            input_boxes=[boxes.tolist()],
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt"
        ).to(device)
        
        sam_outputs = sm(**sam_inputs, multimask_output=False)
        masks = sp.post_process_masks(
            sam_outputs.pred_masks.cpu(), sam_inputs["original_sizes"].cpu(),
        )[0].squeeze(1).numpy().astype(bool)

    return [
        {"box": boxes[i], "label": labels[i], "score": float(scores[i]), "mask": masks[i]}
        for i in range(len(boxes))
    ]


@torch.no_grad()
def detect_and_segment(
    models: Dict[str, Any], rgb: Image.Image, prompt: str, classes: List[str], device: str,
    box_threshold: float, text_threshold: float,
) -> List[Dict[str, Any]]:
    boxes, labels, scores = detect_boxes_dino(
        models, rgb, prompt, device, box_threshold, text_threshold,
    )
    labels = [normalize_label(l, classes) for l in labels]
    return segment_boxes(models, rgb, boxes, labels, scores, device)


@torch.no_grad()
def clip_embed_crop(models: Dict[str, Any], rgb: Image.Image, box: np.ndarray, device: str) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = rgb.crop((x0, y0, x1, y1))

    cp, cm = models["clip_processor"], models["clip"]
    inputs = cp(images=crop, return_tensors="pt").to(device)

    vision_outputs = cm.vision_model(pixel_values=inputs["pixel_values"])
    pooled_output = vision_outputs.pooler_output

    feats = cm.visual_projection(pooled_output)
    feats = feats / feats.norm(dim=-1, keepdim=True)

    return feats.squeeze(0).cpu().numpy().astype(np.float32)


def lift_instance_points(
    points_world: np.ndarray, colors: np.ndarray, uv: np.ndarray, in_bounds: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    candidate = in_bounds.copy()
    candidate[in_bounds] &= mask[uv[in_bounds, 1], uv[in_bounds, 0]]
    return points_world[candidate], colors[candidate]


def already_processed_frames(manifest_path: Path) -> Set[int]:
    if not manifest_path.exists():
        return set()
    done = set()
    with manifest_path.open() as f:
        for line in f:
            try:
                done.add(json.loads(line)["frame_idx"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def find_image_file(images_dir: Path, frame_idx: int) -> Path:
    candidates = [
        images_dir / f"keyframe_{frame_idx:06d}.jpg",
        images_dir / f"keyframe_{frame_idx:06d}.png",
        images_dir / f"frame_{frame_idx:06d}.jpg",
        images_dir / f"frame_{frame_idx:06d}.png",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    matches = list(images_dir.glob(f"*{frame_idx:06d}*.[jp][pn]g"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No keyframe image found for frame_idx {frame_idx:06d} in {images_dir}")


def run(config: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(config["output_dir"])
    instances_dir = out_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    device = config["device"]
    classes = config["classes"]
    models = load_models(config["dino_model"], config["sam2_model"], config["clip_model"])
    prompt = build_dino_prompt(classes)
    logger.info("Grounding DINO prompt: %r", prompt)

    frames_dir = Path(config["frames_dir"])
    images_dir = Path(config["images_dir"])

    npz_files = sorted(frames_dir.glob("frame_*.npz"))
    logger.info("Found %d keyframe NPZ file(s) in %s to process", len(npz_files), frames_dir)
    if not npz_files:
        raise ValueError(f"no frame_*.npz files found in {frames_dir} -- run r3d_preprocess.py first")
    if config["limit"]:
        npz_files = npz_files[: config["limit"]]

    skip_frames = already_processed_frames(manifest_path)
    if skip_frames:
        logger.info("Resuming: %d frames already in manifest, skipping", len(skip_frames))

    summary = {"frames_seen": 0, "frames_skipped_done": 0, "instances_written": 0,
               "frames_skipped_error": 0, "errors": []}

    with open(manifest_path, "a") as manifest_f:
        for npz_path in npz_files:
            summary["frames_seen"] += 1
            frame_idx = None
            try:
                with np.load(npz_path) as data:
                    frame_idx = int(data["frame_idx"])

                    if frame_idx in skip_frames:
                        summary["frames_skipped_done"] += 1
                        continue

                    points_world = data["points_world"]
                    colors = data["colors"]
                    cam_to_world = data["cam_to_world"]
                    intrinsics = data["intrinsics_depth_res"]

                    if "depth_shape" in data:
                        depth_h, depth_w = int(data["depth_shape"][0]), int(data["depth_shape"][1])
                    else:
                        depth_w, depth_h = 192, 256

                image_path = find_image_file(images_dir, frame_idx)
                rgb = Image.open(image_path).convert("RGB")

                # Aspect ratio verification to safeguard projection step
                rgb_aspect = rgb.width / rgb.height
                depth_aspect = depth_w / depth_h
                if not np.isclose(rgb_aspect, depth_aspect, atol=1e-2):
                    logger.warning("Frame %d aspect ratio mismatch: RGB %.2f vs Depth %.2f", 
                                   frame_idx, rgb_aspect, depth_aspect)

                # Rescale depth-resolution intrinsics to RGB resolution
                fx, fy, cx, cy = intrinsics
                fx *= rgb.width / depth_w
                fy *= rgb.height / depth_h
                cx *= rgb.width / depth_w
                cy *= rgb.height / depth_h

                uv, in_bounds = project_points_to_rgb(
                    points_world,
                    cam_to_world,
                    fx, fy, cx, cy,
                    rgb.width, rgb.height,
                )

                detections = detect_and_segment(
                    models, rgb, prompt, classes, device,
                    config["box_threshold"], config["text_threshold"],
                )

                survivors = []
                for n, det in enumerate(detections):
                    inst_points, inst_colors = lift_instance_points(
                        points_world, colors, uv, in_bounds, det["mask"],
                    )
                    if len(inst_points) < config["min_points_per_instance"]:
                        continue
                    survivors.append((n, det, inst_points, inst_colors))

                embeddings = []
                if survivors:
                    with on_device(models["clip"], device):
                        embeddings = [
                            clip_embed_crop(models, rgb, det["box"], device)
                            for _, det, _, _ in survivors
                        ]

                for (n, det, inst_points, inst_colors), embedding in zip(survivors, embeddings):
                    centroid = inst_points.mean(axis=0)

                    inst_path = instances_dir / f"frame_{frame_idx:06d}_inst_{n:02d}.npz"
                    np.savez_compressed(
                        inst_path,
                        label=np.array(det["label"]),
                        score=np.float32(det["score"]),
                        bounding_box=det["box"].astype(np.float32),
                        segmentation_mask=det["mask"].astype(np.uint8),
                        points_world=inst_points.astype(np.float32),
                        colors=inst_colors.astype(np.uint8),
                        clip_embedding=embedding.astype(np.float32),
                    )
                    manifest_f.write(json.dumps({
                        "frame_idx": frame_idx, "instance_id": n, "label": det["label"],
                        "score": det["score"], "box_xyxy": det["box"].tolist(),
                        "centroid": centroid.tolist(), "num_points": int(len(inst_points)),
                        "npz_path": str(inst_path.relative_to(out_dir)),
                    }) + "\n")
                    manifest_f.flush()
                    os.fsync(manifest_f.fileno())
                    summary["instances_written"] += 1

            except Exception as exc:
                summary["frames_skipped_error"] += 1
                summary["errors"].append({"frame_idx": frame_idx, "error": str(exc)})
                logger.error("frame %s failed: %s", frame_idx, exc)

            if summary["frames_seen"] % 25 == 0:
                logger.info("progress: %d/%d frames (instances=%d, errors=%d, resumed=%d)",
                            summary["frames_seen"], len(npz_files),
                            summary["instances_written"], summary["frames_skipped_error"],
                            summary["frames_skipped_done"])

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done. frames=%d instances=%d errors=%d resumed=%d",
                summary["frames_seen"], summary["instances_written"],
                summary["frames_skipped_error"], summary["frames_skipped_done"])
    return summary


def unit_float(value: str) -> float:
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0.0 and 1.0, got {x}")
    return x


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-dir", dest="frames_dir", required=True,
                   help="frames/ directory from r3d_preprocess.py")
    p.add_argument("--images-dir", dest="images_dir", required=True,
                   help="directory containing keyframe_XXXXXX.jpg images")
    p.add_argument("--output", dest="output_dir", default="./r3d_instances")
    p.add_argument("--classes", dest="classes", required=True,
                   help="Comma-separated class names, e.g. 'mug,office chair,microwave'")
    p.add_argument("--box-threshold", dest="box_threshold", type=unit_float, default=0.35)
    p.add_argument("--text-threshold", dest="text_threshold", type=unit_float, default=0.25)
    p.add_argument("--min-points-per-instance", dest="min_points_per_instance", type=int, default=25)
    p.add_argument("--limit", dest="limit", type=int, default=None)
    p.add_argument("--dino-model", dest="dino_model", default="IDEA-Research/grounding-dino-base")
    p.add_argument("--sam2-model", dest="sam2_model", default="facebook/sam2.1-hiera-large")
    p.add_argument("--clip-model", dest="clip_model", default="openai/clip-vit-large-patch14-336")
    p.add_argument("--device", dest="device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-level", dest="log_level", default="INFO")
    return p.parse_args()


def main() -> int:
    config = vars(parse_args())
    config["classes"] = [c for c in config["classes"].split(",") if c.strip()]
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config["log_level"].upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(Path(config["output_dir"]) / "pipeline.log")],
    )
    try:
        summary = run(config)
    except Exception:
        logger.exception("Unexpected failure")
        return 1
    return 0 if summary["instances_written"] > 0 else 4


if __name__ == "__main__":
    sys.exit(main())