#!/usr/bin/env python3
"""
r3d_global_aggregation.py

Step 3 of the ScanLift (ConceptGraphs-style) pipeline: fuse the per-frame
instances written by r3d_detect_segment.py into one global scene database.

An incoming per-frame instance is merged into an existing global instance only
if ALL of the following hold:
    1. same (stripped) label;
    2. CLIP cosine similarity  >  --clip-sim-thresh;
    3. 3D overlap  >=  --spatial-overlap-thresh, where overlap is the fraction
       of the *smaller* point cloud lying within --distance-thresh metres of
       the other cloud (cKDTree nearest-neighbour query).
Check 2 alone would merge two identical chairs side by side; check 3 keeps
them apart. Anything that matches nothing becomes a new global instance.

Outputs (under --output-dir):
    global_instances/global_XXXXX.npz   label, points_world, clip_embedding,
                                        observation_count, mean_score, source_files
    global_manifest.jsonl               one line per global instance

Every output file is written to a temp file, fsync'd, then os.replace'd, so a
crash never leaves a half-written file behind.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Callable, Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger("r3d_global_fusion")

MAX_POINTS_PER_INSTANCE: int = 50_000


@dataclass
class Observation:
    """One validated per-frame instance."""

    label: str
    score: float
    points: np.ndarray  # (N, 3) float32, all finite
    embedding: np.ndarray  # (D,) float32, L2-normalised
    source: str  # instance file name
    tree: cKDTree


@dataclass
class GlobalInstance:
    """A fused object in the global scene."""

    gid: int
    label: str
    points: np.ndarray  # (M, 3) float32, M <= MAX_POINTS_PER_INSTANCE
    embedding: np.ndarray  # (D,) float32, L2-normalised running mean
    observation_count: int
    score_sum: float
    sources: List[str] = field(default_factory=list)
    _tree: Optional[cKDTree] = None

    @property
    def tree(self) -> cKDTree:
        """KD-tree over ``points``; rebuilt lazily after each merge."""
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree


def load_observation(path: Path) -> Observation:
    """Load and validate one per-frame instance file.

    Raises:
        Exception: any I/O, key, shape or value problem (callers log and skip).
    """
    with np.load(path) as data:  # allow_pickle=False: files must be plain arrays
        label = str(data["label"]).strip()
        score = float(data["score"]) if "score" in data.files else 1.0
        points = np.asarray(data["points_world"], dtype=np.float32)
        embedding = np.asarray(data["clip_embedding"], dtype=np.float32)

    if not label:
        raise ValueError("empty label")
    if not np.isfinite(score):
        raise ValueError("non-finite score")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"invalid points_world shape {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("non-finite values in points_world")
    if embedding.ndim != 1 or not np.isfinite(embedding).all():
        raise ValueError(f"invalid clip_embedding shape {embedding.shape} or non-finite values")
    norm = np.linalg.norm(embedding)
    if norm < 1e-8:
        raise ValueError("zero-norm clip_embedding")

    return Observation(label, score, points, embedding / norm, path.name, cKDTree(points))


def overlap_ratio(obs: Observation, inst: GlobalInstance, radius: float) -> float:
    """Fraction of the smaller cloud within ``radius`` of the larger one."""
    if len(obs.points) <= len(inst.points):
        query, tree = obs.points, inst.tree
    else:
        query, tree = inst.points, obs.tree
    dist, _ = tree.query(query, k=1, distance_upper_bound=radius)
    return float(np.isfinite(dist).mean())


class GlobalMap:
    """The set of global instances plus the dual-check matching logic."""

    def __init__(self, clip_sim_thresh: float, spatial_overlap_thresh: float, distance_thresh: float) -> None:
        self.clip_sim_thresh = clip_sim_thresh
        self.spatial_overlap_thresh = spatial_overlap_thresh
        self.distance_thresh = distance_thresh
        self.by_label: Dict[str, List[GlobalInstance]] = {}
        self.dim: Optional[int] = None
        self._next_id = 0

    def instances(self) -> List[GlobalInstance]:
        """All global instances, ordered by id."""
        return sorted((i for v in self.by_label.values() for i in v), key=lambda i: i.gid)

    def find_match(self, obs: Observation) -> Optional[GlobalInstance]:
        """Best global instance passing both checks, or None.

        Candidates are tried in descending CLIP similarity; the first one
        that also passes the 3D overlap check wins.
        """
        cands = self.by_label.get(obs.label, [])
        if not cands:
            return None
        sims = np.stack([c.embedding for c in cands]) @ obs.embedding
        for i in np.argsort(-sims):
            if sims[i] <= self.clip_sim_thresh:
                break  # sorted: nothing further can pass
            if overlap_ratio(obs, cands[i], self.distance_thresh) >= self.spatial_overlap_thresh:
                return cands[i]
        return None

    def add(self, obs: Observation) -> bool:
        """Merge ``obs`` into the map. Returns True if merged, False if new."""
        if self.dim is None:
            self.dim = obs.embedding.shape[0]
        elif obs.embedding.shape[0] != self.dim:
            raise ValueError(f"embedding dim {obs.embedding.shape[0]} != {self.dim}")

        match = self.find_match(obs)
        if match is None:
            self.by_label.setdefault(obs.label, []).append(GlobalInstance(
                self._next_id, obs.label, obs.points, obs.embedding, 1, obs.score, [obs.source],
            ))
            self._next_id += 1
            return False

        n = match.observation_count
        match.points = np.vstack([match.points, obs.points])
        if len(match.points) > MAX_POINTS_PER_INSTANCE:
            match.points = match.points[np.linspace(0, len(match.points) - 1, MAX_POINTS_PER_INSTANCE, dtype=int)]
        emb = (match.embedding * n + obs.embedding) / (n + 1)  # running mean
        match.embedding = (emb / np.linalg.norm(emb)).astype(np.float32)
        match.observation_count = n + 1
        match.score_sum += obs.score
        match.sources.append(obs.source)
        match._tree = None
        return True


def atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write ``path`` via temp file + fsync + os.replace."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_global_map(gmap: GlobalMap, out_dir: Path) -> int:
    """Write global instance files and the manifest; returns the instance count.

    The manifest is written last and is the commit point. Stale
    ``global_*.npz`` files from earlier runs are removed afterwards.
    """
    global_dir = out_dir / "global_instances"
    global_dir.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    names = set()
    for inst in gmap.instances():
        name = f"global_{inst.gid:05d}.npz"
        names.add(name)
        mean_score = inst.score_sum / inst.observation_count
        atomic_write(global_dir / name, lambda f, i=inst, m=mean_score: np.savez_compressed(
            f,
            label=np.array(i.label),
            points_world=i.points.astype(np.float32),
            clip_embedding=i.embedding.astype(np.float32),
            observation_count=np.int64(i.observation_count),
            mean_score=np.float32(m),
            source_files=np.array(i.sources),
        ))
        lines.append(json.dumps({
            "global_id": inst.gid, "label": inst.label, "num_points": int(len(inst.points)),
            "centroid": inst.points.mean(axis=0).tolist(),
            "observation_count": inst.observation_count, "mean_score": mean_score,
            "source_files": inst.sources, "npz_path": f"global_instances/{name}",
        }) + "\n")

    atomic_write(out_dir / "global_manifest.jsonl", lambda f: f.write("".join(lines).encode("utf-8")))

    for stale in global_dir.glob("global_*.npz"):
        if stale.name not in names:
            stale.unlink()
    return len(lines)


def run(args: argparse.Namespace) -> int:
    """Fuse all instance files; returns a process exit code."""
    files = sorted(args.instances_dir.glob("frame_*_inst_*.npz"))
    if not files:
        logger.error("no frame_*_inst_*.npz files in %s -- run r3d_detect_segment.py first", args.instances_dir)
        return 3
    logger.info("Fusing %d per-frame instance file(s) from %s", len(files), args.instances_dir)

    gmap = GlobalMap(args.clip_sim_thresh, args.spatial_overlap_thresh, args.distance_thresh)
    merged = created = skipped = 0
    for n, path in enumerate(files, start=1):
        try:
            if gmap.add(load_observation(path)):
                merged += 1
            else:
                created += 1
        except Exception as exc:
            skipped += 1
            logger.warning("skipping %s: %s", path.name, exc)
        if n % 100 == 0:
            logger.info("progress: %d/%d (global=%d merged=%d skipped=%d)",
                        n, len(files), created, merged, skipped)

    total = save_global_map(gmap, args.output_dir)
    logger.info("Done. files=%d global_instances=%d merged=%d skipped=%d",
                len(files), total, merged, skipped)
    return 0 if total > 0 else 4


def unit_float(value: str) -> float:
    """argparse type: float in [0, 1]."""
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0.0 and 1.0, got {x}")
    return x


def positive_float(value: str) -> float:
    """argparse type: float > 0."""
    x = float(value)
    if not x > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {x}")
    return x


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instances-dir", type=Path, required=True,
                   help="instances/ directory from r3d_detect_segment.py")
    p.add_argument("--output-dir", type=Path, default=Path("./r3d_global"))
    p.add_argument("--clip-sim-thresh", type=unit_float, default=0.82,
                   help="min CLIP cosine similarity to merge")
    p.add_argument("--spatial-overlap-thresh", type=unit_float, default=0.40,
                   help="min fraction of the smaller cloud within --distance-thresh of the other")
    p.add_argument("--distance-thresh", type=positive_float, default=0.05,
                   help="3D proximity radius in metres")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(args.output_dir / "fusion.log")],
    )
    try:
        return run(args)
    except Exception:
        logger.exception("Unexpected failure")
        return 1


if __name__ == "__main__":
    sys.exit(main())