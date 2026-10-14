#!/usr/bin/env python3
"""
r3d_detect_segment.py

Step 2 of the ScanLift (ConceptGraphs-style) pipeline: open-vocabulary 2D
detection (Grounding DINO) + promptable segmentation (SAM 2) + CLIP embedding,
lifted into the 3D world-space point clouds produced by r3d_preprocess.py.

Per keyframe:
    1. Grounding DINO detects boxes for the requested classes.
    2. Labels are normalised to the class list (strict fuzzy cutoff);
       empty/unmatched labels, tiny boxes and duplicates are dropped
       (permissive per-class NMS, so nested objects such as a pillow on a bed
       survive).
    3. SAM 2 turns each box into a mask (box prompt only).
    4. The mask is eroded, then lifted to 3D by projecting the frame's world
       points into the RGB image.
    5. Mask-bleed guardrails: only the largest spatially connected 3D
       component is kept, and instances larger than their per-label extent
       cap are rejected.
    6. A KD-tree overlap filter removes same-label duplicates within the frame.
    7. Surviving instances get a batched, L2-normalised CLIP embedding.
    8. Instance ``.npz`` files and ``manifest.jsonl`` lines are written
       incrementally and fsync'd, so the run is resumable.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

torch.set_num_threads(2)

logger = logging.getLogger("r3d_detect_segment")

# Portrait LiDAR depth map (height, width) used when an NPZ has no ``depth_shape``.
DEFAULT_DEPTH_HW: Tuple[int, int] = (256, 192)
# Boxes narrower/shorter than this (pixels) are treated as degenerate.
MIN_BOX_SIDE_PX: float = 2.0


@dataclass
class Instance:
    """One detected object in one frame, lifted to 3D."""

    label: str
    score: float
    box: np.ndarray  # (4,) xyxy, RGB pixel coordinates
    mask: np.ndarray  # (H, W) bool, RGB resolution (original, un-eroded)
    points: np.ndarray  # (M, 3) world coordinates
    colors: np.ndarray  # (M, 3) uint8
    embedding: Optional[np.ndarray] = None  # (D,) float32, L2-normalised


@contextmanager
def on_device(model: torch.nn.Module, device: str) -> Iterator[torch.nn.Module]:
    """Temporarily move ``model`` to ``device``, then park it back on the CPU."""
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
    """Project world points into RGB pixel coordinates.

    Camera convention: +X right, +Y up, camera looks down -Z.

    Returns:
        uv: (N, 2) int32 pixel coordinates (x, y); only meaningful where
            ``in_bounds`` is True.
        in_bounds: (N,) bool, True for points in front of the camera that
            land inside the image.
    """
    R, t = cam_to_world[:3, :3], cam_to_world[:3, 3]
    points_cam = (points_world - t) @ R

    z = -points_cam[:, 2]
    in_front = z > 1e-6
    z_safe = np.where(in_front, z, 1.0)

    u = points_cam[:, 0] * fx / z_safe + cx
    v = cy - points_cam[:, 1] * fy / z_safe
    in_bounds = in_front & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    return np.stack([u, v], axis=1).astype(np.int32), in_bounds


def load_models(dino_model: str, sam2_model: str, clip_model: str) -> Dict[str, Any]:
    """Load Grounding DINO, SAM 2 and CLIP (all on CPU, in eval mode)."""
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        CLIPModel,
        CLIPProcessor,
        Sam2Model,
        Sam2Processor,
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
    """Grounding DINO text prompt: ``"mug . office chair ."``."""
    return " . ".join(c.strip().lower() for c in classes if c.strip()) + " ."


def normalize_label(label: str, classes: List[str], cutoff: float = 0.8) -> Optional[str]:
    """Map a DINO label onto the user's class list.

    Substring matches win; otherwise a fuzzy match at ``cutoff`` (strict by
    default, so a stray label is dropped rather than mislabelled). Returns
    None for empty labels or labels that match no class, so callers can drop
    them.
    """
    label_l = label.strip().lower()
    if not label_l:
        return None
    for c in classes:
        c_l = c.strip().lower()
        if c_l and (label_l in c_l or c_l in label_l):
            return c
    lowered = [c.strip().lower() for c in classes]
    match = difflib.get_close_matches(label_l, lowered, n=1, cutoff=cutoff)
    return classes[lowered.index(match[0])] if match else None


@torch.no_grad()
def detect_boxes_dino(
    models: Dict[str, Any], rgb: Image.Image, prompt: str, classes: List[str],
    device: str, box_threshold: float, text_threshold: float,
    nms_iou: float, max_detections: int, label_cutoff: float = 0.8,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Run Grounding DINO and clean up its detections.

    Cleanup: normalise labels (dropping empty/unmatched), drop degenerate
    boxes, apply per-class NMS at a permissive IoU (so nested objects of
    different classes are kept), and keep the top ``max_detections`` by score.

    Returns:
        boxes (K, 4) xyxy float32, labels (K,), scores (K,) float32.
    """
    dp, dm = models["dino_processor"], models["dino"]
    with on_device(dm, device):
        inputs = dp(images=rgb, text=prompt, return_tensors="pt").to(device)
        outputs = dm(**inputs)
        kwargs = {"text_threshold": text_threshold, "target_sizes": [(rgb.height, rgb.width)]}
        try:  # newer transformers: ``threshold``; older: ``box_threshold``
            results = dp.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_threshold, **kwargs)[0]
        except TypeError:
            results = dp.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_threshold, **kwargs)[0]

    boxes = results["boxes"].float().cpu().numpy()
    scores = results["scores"].float().cpu().numpy()
    raw_labels = results.get("text_labels", results.get("labels", []))
    raw_labels = [str(l) for l in raw_labels]

    labels = [normalize_label(l, classes, label_cutoff) for l in raw_labels]
    wh = boxes[:, 2:] - boxes[:, :2]
    keep = np.array(
        [l is not None and bool((s >= MIN_BOX_SIDE_PX).all()) for l, s in zip(labels, wh)],
        dtype=bool,
    )
    boxes, scores = boxes[keep], scores[keep]
    labels = [l for l, k in zip(labels, keep) if k]
    if not labels:
        return np.zeros((0, 4), np.float32), [], np.zeros((0,), np.float32)

    class_ids = torch.tensor([classes.index(l) for l in labels])
    order = ops.batched_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), class_ids, iou_threshold=nms_iou,
    ).numpy()[:max_detections]
    return boxes[order], [labels[i] for i in order], scores[order]


@torch.no_grad()
def segment_boxes(
    models: Dict[str, Any], rgb: Image.Image, boxes: np.ndarray, device: str,
) -> np.ndarray:
    """Segment every box with SAM 2 (box prompt only).

    Returns:
        (K, H, W) bool masks at the RGB image resolution.
    """
    sp, sm = models["sam2_processor"], models["sam2"]
    with on_device(sm, device):
        sam_inputs = sp(images=rgb, input_boxes=[boxes.tolist()], return_tensors="pt").to(device)
        sam_outputs = sm(**sam_inputs, multimask_output=False)
        masks = sp.post_process_masks(
            sam_outputs.pred_masks.cpu(), sam_inputs["original_sizes"].cpu(),
        )[0]
    return masks.squeeze(1).numpy().astype(bool)


@torch.no_grad()
def clip_embed_crops(
    models: Dict[str, Any], rgb: Image.Image, boxes: List[np.ndarray], device: str,
) -> np.ndarray:
    """Batched, L2-normalised CLIP image embeddings of box crops.

    Returns:
        (K, D) float32.
    """
    crops = []
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(rgb.width, int(np.ceil(x1))), min(rgb.height, int(np.ceil(y1)))
        crops.append(rgb.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))))

    cp, cm = models["clip_processor"], models["clip"]
    with on_device(cm, device):
        pixel_values = cp(images=crops, return_tensors="pt")["pixel_values"].to(device)
        pooled = cm.vision_model(pixel_values=pixel_values).pooler_output
        feats = cm.visual_projection(pooled)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)


def lift_instance_points(
    points_world: np.ndarray, colors: np.ndarray, uv: np.ndarray,
    in_bounds: np.ndarray, mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select the 3D points (and colours) whose projection falls inside ``mask``."""
    candidate = in_bounds.copy()
    candidate[in_bounds] &= mask[uv[in_bounds, 1], uv[in_bounds, 0]]
    return points_world[candidate], colors[candidate]


def clean_instance(
    points: np.ndarray, colors: np.ndarray, link_radius: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only the largest spatially connected component.

    Mask edges often capture background depth pixels (one depth pixel spans
    several RGB pixels). Those points sit far from the object in 3D, so they
    form separate components and are dropped here.
    """
    if len(points) < 2:
        return points, colors
    pairs = cKDTree(points).query_pairs(link_radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, comp = connected_components(graph, directed=False)
    keep = comp == np.bincount(comp).argmax()
    return points[keep], colors[keep]


def filter_instances_3d(
    instances: List[Instance], radius: float, overlap_thresh: float,
) -> List[Instance]:
    """Drop redundant same-label instances using a 3D KD-tree.

    Instances are visited by descending score. An instance is a duplicate of
    an already-kept instance with the same label if at least
    ``overlap_thresh`` of its points lie within ``radius`` (metres) of that
    instance's points. Different labels never suppress each other, so nested
    objects (pillow on bed) are preserved.
    """
    kept: List[Instance] = []
    trees: List[cKDTree] = []
    for inst in sorted(instances, key=lambda i: i.score, reverse=True):
        is_dup = False
        for other, tree in zip(kept, trees):
            if other.label != inst.label:
                continue
            dist, _ = tree.query(inst.points, k=1, distance_upper_bound=radius)
            if np.isfinite(dist).mean() >= overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(inst)
            trees.append(cKDTree(inst.points))
    return kept


def already_processed_frames(manifest_path: Path) -> Set[int]:
    """Frame indices that already have at least one line in the manifest."""
    if not manifest_path.exists():
        return set()
    done: Set[int] = set()
    with manifest_path.open() as f:
        for line in f:
            try:
                done.add(int(json.loads(line)["frame_idx"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


def find_image_file(images_dir: Path, frame_idx: int) -> Path:
    """Locate the RGB keyframe image for ``frame_idx``."""
    for prefix in ("keyframe", "frame"):
        for ext in ("jpg", "png"):
            cand = images_dir / f"{prefix}_{frame_idx:06d}.{ext}"
            if cand.exists():
                return cand
    matches = sorted(images_dir.glob(f"*{frame_idx:06d}*.[jp][pn]g"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No keyframe image for frame_idx {frame_idx:06d} in {images_dir}")


def process_frame(
    npz_path: Path, config: Dict[str, Any], models: Dict[str, Any], prompt: str,
    skip_frames: Set[int], out_dir: Path,
) -> Optional[List[Dict[str, Any]]]:
    """Process one keyframe NPZ.

    Writes the instance ``.npz`` files and returns the manifest records for
    the frame, or None if the frame was already processed.
    """
    with np.load(npz_path) as data:
        frame_idx = int(data["frame_idx"])
        if frame_idx in skip_frames:
            return None
        points_world = data["points_world"]
        colors = data["colors"]
        cam_to_world = data["cam_to_world"]
        fx, fy, cx, cy = (float(v) for v in data["intrinsics_depth_res"])
        depth_h, depth_w = (
            (int(v) for v in data["depth_shape"]) if "depth_shape" in data.files else DEFAULT_DEPTH_HW
        )

    if len(points_world) == 0:
        return []

    with Image.open(find_image_file(Path(config["images_dir"]), frame_idx)) as im:
        rgb = im.convert("RGB")

    if not np.isclose(rgb.width / rgb.height, depth_w / depth_h, atol=1e-2):
        logger.warning("Frame %d aspect mismatch: RGB %dx%d vs depth %dx%d",
                       frame_idx, rgb.width, rgb.height, depth_w, depth_h)

    sx, sy = rgb.width / depth_w, rgb.height / depth_h
    uv, in_bounds = project_points_to_rgb(
        points_world, cam_to_world, fx * sx, fy * sy, cx * sx, cy * sy, rgb.width, rgb.height,
    )

    boxes, labels, scores = detect_boxes_dino(
        models, rgb, prompt, config["classes"], config["device"],
        config["box_threshold"], config["text_threshold"],
        config["nms_iou"], config["max_detections"], config["label_cutoff"],
    )
    if len(boxes) == 0:
        return []
    masks = segment_boxes(models, rgb, boxes, config["device"])

    instances: List[Instance] = []
    for box, label, score, mask in zip(boxes, labels, scores, masks):
        # Erode only the copy used for lifting; the saved mask stays original.
        # (iterations=0 would mean "until stable" in scipy, hence the guard.)
        lift_mask = binary_erosion(mask, iterations=config["erode_px"]) if config["erode_px"] > 0 else mask
        pts, cols = lift_instance_points(points_world, colors, uv, in_bounds, lift_mask)
        pts, cols = clean_instance(pts, cols, config["link_radius"])
        if len(pts) < config["min_points_per_instance"]:
            continue
        if np.ptp(pts, axis=0).max() > config["extent_caps"].get(label, config["max_extent"]):
            logger.debug("frame %d: dropped oversized %r (extent %.2f m)",
                         frame_idx, label, np.ptp(pts, axis=0).max())
            continue
        instances.append(Instance(label, float(score), box, mask, pts, cols))

    instances = filter_instances_3d(instances, config["dedup_radius"], config["dedup_overlap"])
    if not instances:
        return []

    embeddings = clip_embed_crops(models, rgb, [i.box for i in instances], config["device"])

    records: List[Dict[str, Any]] = []
    for n, (inst, emb) in enumerate(zip(instances, embeddings)):
        inst_path = out_dir / "instances" / f"frame_{frame_idx:06d}_inst_{n:02d}.npz"
        np.savez_compressed(
            inst_path,
            label=np.array(inst.label),
            score=np.float32(inst.score),
            bounding_box=inst.box.astype(np.float32),
            segmentation_mask=inst.mask.astype(np.uint8),
            points_world=inst.points.astype(np.float32),
            colors=inst.colors.astype(np.uint8),
            clip_embedding=emb,
        )
        records.append({
            "frame_idx": frame_idx, "instance_id": n, "label": inst.label,
            "score": inst.score, "box_xyxy": inst.box.tolist(),
            "centroid": inst.points.mean(axis=0).tolist(), "num_points": int(len(inst.points)),
            "npz_path": str(inst_path.relative_to(out_dir)),
        })
    return records


def run(config: Dict[str, Any]) -> Dict[str, Any]:
    """Process all keyframes; returns (and writes) a summary dict."""
    out_dir = Path(config["output_dir"])
    (out_dir / "instances").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    frames_dir = Path(config["frames_dir"])
    npz_files = sorted(frames_dir.glob("frame_*.npz"))
    if not npz_files:
        raise ValueError(f"no frame_*.npz files found in {frames_dir} -- run r3d_preprocess.py first")
    if config["limit"]:
        npz_files = npz_files[: config["limit"]]
    logger.info("Processing %d keyframe NPZ file(s) from %s", len(npz_files), frames_dir)

    models = load_models(config["dino_model"], config["sam2_model"], config["clip_model"])
    prompt = build_dino_prompt(config["classes"])
    logger.info("Grounding DINO prompt: %r", prompt)

    skip_frames = already_processed_frames(manifest_path)
    if skip_frames:
        logger.info("Resuming: %d frames already in manifest, skipping", len(skip_frames))

    summary: Dict[str, Any] = {
        "frames_seen": 0, "frames_skipped_done": 0, "instances_written": 0,
        "frames_skipped_error": 0, "errors": [],
    }

    with manifest_path.open("a") as manifest_f:
        for npz_path in npz_files:
            summary["frames_seen"] += 1
            try:
                records = process_frame(npz_path, config, models, prompt, skip_frames, out_dir)
                if records is None:
                    summary["frames_skipped_done"] += 1
                elif records:
                    # One write per frame: instance files already exist, so a
                    # frame appears in the manifest only if it fully succeeded.
                    manifest_f.write("".join(json.dumps(r) + "\n" for r in records))
                    manifest_f.flush()
                    os.fsync(manifest_f.fileno())
                    summary["instances_written"] += len(records)
            except Exception as exc:
                summary["frames_skipped_error"] += 1
                summary["errors"].append({"file": npz_path.name, "error": str(exc)})
                logger.exception("%s failed: %s", npz_path.name, exc)

            if summary["frames_seen"] % 25 == 0:
                logger.info("progress: %d/%d frames (instances=%d, errors=%d, resumed=%d)",
                            summary["frames_seen"], len(npz_files), summary["instances_written"],
                            summary["frames_skipped_error"], summary["frames_skipped_done"])

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done. frames=%d instances=%d errors=%d resumed=%d",
                summary["frames_seen"], summary["instances_written"],
                summary["frames_skipped_error"], summary["frames_skipped_done"])
    return summary


def unit_float(value: str) -> float:
    """argparse type: float in [0, 1]."""
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0.0 and 1.0, got {x}")
    return x


def extent_caps(value: str) -> Dict[str, float]:
    """argparse type: ``'mug=0.25,pillow=0.9'`` -> ``{'mug': 0.25, 'pillow': 0.9}``."""
    try:
        return {k.strip(): float(v) for k, v in (kv.split("=") for kv in value.split(",") if kv.strip())}
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'label=metres,label=metres', got {value!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames-dir", dest="frames_dir", required=True,
                   help="frames/ directory from r3d_preprocess.py")
    p.add_argument("--images-dir", dest="images_dir", required=True,
                   help="directory containing keyframe_XXXXXX.jpg images")
    p.add_argument("--output", dest="output_dir", default="./r3d_instances")
    p.add_argument("--classes", required=True,
                   help="Comma-separated class names, e.g. 'mug,office chair,microwave'")
    p.add_argument("--box-threshold", dest="box_threshold", type=unit_float, default=0.35)
    p.add_argument("--text-threshold", dest="text_threshold", type=unit_float, default=0.25)
    p.add_argument("--label-cutoff", dest="label_cutoff", type=unit_float, default=0.8,
                   help="difflib cutoff for fuzzy label matching (higher = stricter)")
    p.add_argument("--nms-iou", dest="nms_iou", type=unit_float, default=0.85,
                   help="per-class 2D NMS IoU; high keeps nested objects")
    p.add_argument("--max-detections", dest="max_detections", type=int, default=40)
    p.add_argument("--min-points-per-instance", dest="min_points_per_instance", type=int, default=25)
    p.add_argument("--erode-px", dest="erode_px", type=int, default=4,
                   help="mask erosion (RGB px) before 3D lift; 0 disables")
    p.add_argument("--link-radius", dest="link_radius", type=float, default=0.05,
                   help="metres; points farther apart than this belong to different components")
    p.add_argument("--max-extent", dest="max_extent", type=float, default=3.0,
                   help="default max object extent in metres (any axis)")
    p.add_argument("--extent-caps", dest="extent_caps", type=extent_caps, default="",
                   help="per-label extent caps in metres, e.g. 'mug=0.25,pillow=0.9' "
                        "(names must match --classes exactly)")
    p.add_argument("--dedup-radius", dest="dedup_radius", type=float, default=0.03,
                   help="3D duplicate radius in metres")
    p.add_argument("--dedup-overlap", dest="dedup_overlap", type=unit_float, default=0.8,
                   help="fraction of points within radius to call an instance a duplicate")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dino-model", dest="dino_model", default="IDEA-Research/grounding-dino-base")
    p.add_argument("--sam2-model", dest="sam2_model", default="facebook/sam2.1-hiera-large")
    p.add_argument("--clip-model", dest="clip_model", default="openai/clip-vit-large-patch14-336")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-level", dest="log_level", default="INFO")
    return p.parse_args()


def main() -> int:
    config = vars(parse_args())
    config["classes"] = [c.strip() for c in config["classes"].split(",") if c.strip()]
    if not config["classes"]:
        print("error: --classes is empty", file=sys.stderr)
        return 2
    unknown = set(config["extent_caps"]) - set(config["classes"])
    if unknown:
        print(f"error: --extent-caps names not in --classes: {sorted(unknown)}", file=sys.stderr)
        return 2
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