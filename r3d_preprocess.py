#!/usr/bin/env python3
"""
r3d_preprocess.py

Preprocess Record3D (.r3d) RGBD captures into per-frame world-space colored point clouds
with pose-based keyframe filtering, for Grounding DINO + SAM 2 -> CLIP -> Neo4j.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

try:
    import liblzfse
except ImportError as exc:
    raise ImportError("pyliblzfse is required: pip install pyliblzfse") from exc

logger = logging.getLogger("r3d_preprocess")

REQUIRED_META_KEYS = ("w", "h", "dw", "dh", "poses", "perFrameIntrinsicCoeffs",
                       "frameTimestamps", "cameraType")


# --------------------------------------------------------------------------- #
# Core Geometry & Selection
# --------------------------------------------------------------------------- #

def is_keyframe(curr_pose: np.ndarray, last_pose: Optional[np.ndarray],
                 trans_thresh: float, rot_thresh: float) -> bool:
    if last_pose is None:
        return True
    if np.linalg.norm(curr_pose[:3, 3] - last_pose[:3, 3]) >= trans_thresh:
        return True
    rel_rot = last_pose[:3, :3].T @ curr_pose[:3, :3]
    return bool(np.degrees(np.linalg.norm(Rotation.from_matrix(rel_rot).as_rotvec())) >= rot_thresh)


def floor_plane_rms(points_world: np.ndarray, floor_percentile: float = 15.0) -> float:
    if len(points_world) < 10:
        return float("inf")
    floor_pts = points_world[points_world[:, 1] <= np.percentile(points_world[:, 1], floor_percentile)]
    if len(floor_pts) < 10:
        return float("inf")
    origin, normal = trimesh.points.plane_fit(floor_pts)
    return float(np.sqrt(np.mean(((floor_pts - origin) @ normal) ** 2)))


def backproject(
    depth: np.ndarray, conf: np.ndarray, rgb: np.ndarray,
    fx: float, fy: float, cx: float, cy: float, conf_thresh: int,
    min_depth: float, max_depth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if fx <= 0 or fy <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
        raise ValueError(f"malformed intrinsics: fx={fx} fy={fy} cx={cx} cy={cy}")

    valid = (conf >= conf_thresh) & (depth >= min_depth) & (depth <= max_depth) & np.isfinite(depth)
    if not np.any(valid):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

    vs, us = np.nonzero(valid)
    z = depth[vs, us].astype(np.float64)
    x, y = (us - cx) * z / fx, (vs - cy) * z / fy
    points_cam = np.stack([x, -y, -z], axis=1)  # ARKit GL space: (+X right, +Y up, -Z back)

    dh, dw = depth.shape
    rh, rw = rgb.shape[:2]
    ru = np.clip((us * rw / dw).astype(int), 0, rw - 1)
    rv = np.clip((vs * rh / dh).astype(int), 0, rh - 1)
    colors = rgb[rv, ru]

    finite = np.isfinite(points_cam).all(axis=1)  # guards against fx/fy=0 or overflow
    if not finite.all():
        logger.warning("dropped %d non-finite point(s) after back-projection", (~finite).sum())
    return points_cam[finite], colors[finite]


def pose_to_matrix(pose: List[float], quat_order: str) -> np.ndarray:
    q, t = (pose[0:4], pose[4:7]) if quat_order == "xyzw" else ([pose[1], pose[2], pose[3], pose[0]], pose[4:7])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(q).as_matrix(), t
    return T


# --------------------------------------------------------------------------- #
# Archive I/O & Processing
# --------------------------------------------------------------------------- #

def open_archive(path: str) -> Tuple[zipfile.ZipFile, Dict[str, Any], List[int]]:
    zf = zipfile.ZipFile(path, "r")  # raises BadZipFile with a clear message on its own
    if "metadata" not in zf.namelist():
        zf.close()
        raise ValueError(f"'{path}' has no 'metadata' entry -- not a Record3D RGBD export")

    meta = json.loads(zf.read("metadata"))
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        zf.close()
        raise ValueError(f"'{path}' metadata is missing required keys: {missing}")
    if len(meta["poses"]) != len(meta["perFrameIntrinsicCoeffs"]):
        zf.close()
        raise ValueError("metadata poses / perFrameIntrinsicCoeffs length mismatch")

    on_disk = sorted(int(Path(n).stem) for n in zf.namelist() if n.startswith("rgbd/") and n.endswith(".jpg"))
    frame_indices = [idx for idx in on_disk if idx < len(meta["poses"])]
    if not frame_indices:
        zf.close()
        raise ValueError("no on-disk rgbd/*.jpg frames align with the pose list")
    if len(frame_indices) != len(on_disk):
        logger.warning("%d on-disk frame(s) exceed the pose list length and were dropped",
                        len(on_disk) - len(frame_indices))
    if meta["cameraType"] != 1:
        logger.warning("cameraType=%s (expected 1 for LiDAR back camera)", meta["cameraType"])

    logger.info("Opened %s: %d frames, rgb=%dx%d depth=%dx%d fps=%s",
                path, len(frame_indices), meta["w"], meta["h"], meta["dw"], meta["dh"], meta.get("fps"))
    return zf, meta, frame_indices


def project_frame(zf: zipfile.ZipFile, meta: Dict[str, Any], frame_idx: int,
                   quat_order: str, conf_thresh: int, min_depth: float, max_depth: float
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    rgb = np.array(Image.open(io.BytesIO(zf.read(f"rgbd/{frame_idx}.jpg"))).convert("RGB"))
    depth = np.frombuffer(liblzfse.decompress(zf.read(f"rgbd/{frame_idx}.depth")),
                           dtype=np.float32).reshape(meta["dh"], meta["dw"])
    conf = np.frombuffer(liblzfse.decompress(zf.read(f"rgbd/{frame_idx}.conf")),
                          dtype=np.uint8).reshape(meta["dh"], meta["dw"])

    sx, sy = meta["dw"] / meta["w"], meta["dh"] / meta["h"]
    fx, fy, cx, cy = meta["perFrameIntrinsicCoeffs"][frame_idx]
    fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
    points_cam, colors = backproject(depth, conf, rgb, fx, fy, cx, cy, conf_thresh, min_depth, max_depth)

    if points_cam.shape[0] == 0:
        raise ValueError(f"frame {frame_idx}: no points survived depth/confidence filters")

    cam_to_world = pose_to_matrix(meta["poses"][frame_idx], quat_order)
    points_world = trimesh.transform_points(points_cam, cam_to_world)
    return points_world, colors, cam_to_world, (fx, fy, cx, cy)


def resolve_quat_order(zf: zipfile.ZipFile, meta: Dict[str, Any], frame_idx: int,
                        conf_thresh: int, min_depth: float, max_depth: float,
                        out_dir: Path) -> Tuple[str, Dict[str, float]]:
    residuals: Dict[str, float] = {}
    for order in ("xyzw", "wxyz"):
        points_world, colors, _, _ = project_frame(zf, meta, frame_idx, order, conf_thresh, min_depth, max_depth)
        residuals[order] = floor_plane_rms(points_world)
        trimesh.PointCloud(points_world, colors=colors).export(
            out_dir / f"sanity_check_frame{frame_idx}_{order}.ply"
        )
        logger.info("quat_order='%s' floor RMS residual=%.5fm", order, residuals[order])

    if all(v == float("inf") for v in residuals.values()):
        logger.warning("no floor plane detected for either quaternion order on frame %d -- "
                        "the sanity frame may not see the floor. Falling back to 'wxyz' "
                        "(iOS/ARKit default); inspect the .ply files and pass --quat-order "
                        "explicitly if this is wrong.", frame_idx)
        return "wxyz", residuals

    best = min(residuals, key=residuals.get)
    logger.info("Resolved quaternion order: '%s'. Open sanity_check_*.ply to confirm visually.", best)
    return best, residuals


# --------------------------------------------------------------------------- #
# Execution Pipeline
# --------------------------------------------------------------------------- #

def run(config: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(config["output_dir"])
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "input_path": config["input_path"], "frames_processed": 0,
        "frames_skipped_keyframe": 0, "frames_skipped_error": 0, "errors": [],
    }
    summary_path = out_dir / "summary.json"

    zf, meta, frame_indices = open_archive(config["input_path"])
    try:
        quat_order = config["quat_order"]
        if quat_order == "auto":
            sanity_idx = frame_indices[config["sanity_frame_index"] or len(frame_indices) // 2]
            quat_order, residuals = resolve_quat_order(
                zf, meta, sanity_idx, config["confidence_threshold"],
                config["min_depth"], config["max_depth"], out_dir,
            )
            summary["quat_residuals"] = residuals
        summary["resolved_quat_order"] = quat_order

        positions = frame_indices[::config["frame_stride"]][:config["max_frames"]]
        logger.info("Processing %d of %d frames (stride=%d)", len(positions), len(frame_indices),
                    config["frame_stride"])

        last_keyframe_pose, poses_by_frame, selected = None, {}, []

        for n, frame_idx in enumerate(positions, start=1):
            try:
                cam_to_world = pose_to_matrix(meta["poses"][frame_idx], quat_order)
                poses_by_frame[frame_idx] = cam_to_world

                if not is_keyframe(cam_to_world, last_keyframe_pose, config["trans_thresh"], config["rot_thresh"]):
                    summary["frames_skipped_keyframe"] += 1
                    continue

                points_world, colors, _, intrinsics = project_frame(
                    zf, meta, frame_idx, quat_order, config["confidence_threshold"],
                    config["min_depth"], config["max_depth"],
                )
                np.savez_compressed(
                    frames_dir / f"frame_{frame_idx:06d}.npz",
                    frame_idx=frame_idx,
                    points_world=points_world.astype(np.float32),
                    colors=colors.astype(np.uint8),
                    cam_to_world=cam_to_world.astype(np.float32),
                    intrinsics_depth_res=np.array(intrinsics, dtype=np.float32),
                    timestamp=meta["frameTimestamps"][frame_idx],
                )
                last_keyframe_pose = cam_to_world
                selected.append(frame_idx)
                summary["frames_processed"] += 1

            except Exception as exc:
                summary["frames_skipped_error"] += 1
                summary["errors"].append({"frame_idx": frame_idx, "error": str(exc)})
                logger.error("frame %d failed: %s", frame_idx, exc)

            if n % 100 == 0 or n == len(positions):
                logger.info("progress: %d/%d frames (processed=%d, keyframe-skipped=%d, errors=%d)",
                            n, len(positions), summary["frames_processed"],
                            summary["frames_skipped_keyframe"], summary["frames_skipped_error"])
                summary_path.write_text(json.dumps(summary, indent=2))  # checkpoint, survives a crash

        translations = np.array([poses_by_frame[i][:3, 3] for i in selected])
        gaps = np.linalg.norm(np.diff(translations, axis=0), axis=1) if len(selected) > 1 else np.array([0.0])
        summary["metrics"] = {
            "frame_reduction_ratio": round(1 - len(selected) / len(positions), 4) if positions else 0.0,
            "total_keyframes": len(selected),
            "mean_spatial_gap_m": round(float(gaps.mean()), 4),
        }
    finally:
        zf.close()
        summary_path.write_text(json.dumps(summary, indent=2))

    logger.info("Done. processed=%d keyframe_skipped=%d errors=%d",
                summary["frames_processed"], summary["frames_skipped_keyframe"], summary["frames_skipped_error"])
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", dest="input_path", default=os.environ.get("R3D_INPUT_PATH"),
                   required=not os.environ.get("R3D_INPUT_PATH"))
    p.add_argument("--output", dest="output_dir", default=os.environ.get("R3D_OUTPUT_DIR", "./r3d_output"))
    p.add_argument("--conf-threshold", dest="confidence_threshold", type=int,
                   default=int(os.environ.get("R3D_CONF_THRESHOLD", 2)), choices=[0, 1, 2])
    p.add_argument("--quat-order", dest="quat_order", default=os.environ.get("R3D_QUAT_ORDER", "auto"),
                   choices=["xyzw", "wxyz", "auto"])
    p.add_argument("--stride", dest="frame_stride", type=int, default=int(os.environ.get("R3D_FRAME_STRIDE", 1)))
    p.add_argument("--trans-thresh", dest="trans_thresh", type=float, default=0.15,
                   help="Min camera translation (m) between keyframes")
    p.add_argument("--rot-thresh", dest="rot_thresh", type=float, default=10.0,
                   help="Min camera rotation (deg) between keyframes")
    p.add_argument("--min-depth", dest="min_depth", type=float, default=0.3,
                   help="Discard depth samples closer than this (m) -- ARKit LiDAR near-field is noisy below ~0.3m")
    p.add_argument("--max-depth", dest="max_depth", type=float, default=6.0,
                   help="Discard depth samples farther than this (m)")
    p.add_argument("--sanity-frame", dest="sanity_frame_index", type=int, default=None,
                   help="List position (not on-disk index) used for quaternion-order resolution")
    p.add_argument("--max-frames", dest="max_frames", type=int, default=None)
    p.add_argument("--log-level", dest="log_level", default=os.environ.get("R3D_LOG_LEVEL", "INFO"))
    return p.parse_args()


def main() -> int:
    config = vars(parse_args())
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config["log_level"].upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(Path(config["output_dir"]) / "pipeline.log")],
    )
    try:
        summary = run(config)
    except (ValueError, zipfile.BadZipFile) as exc:
        logger.error("Archive/config error: %s", exc)
        return 3
    except Exception:
        logger.exception("Unexpected failure")
        return 1
    return 0 if summary["frames_processed"] > 0 else 4


if __name__ == "__main__":
    sys.exit(main())