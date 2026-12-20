# voxelIQ

*End-to-end 3D instance detection, segmentation, and global object aggregation pipeline for indoor RGB-D / LiDAR scans*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![3D](https://img.shields.io/badge/3D-Open3D%20%7C%20Trimesh-4B8BBE)
![Models](https://img.shields.io/badge/Models-Grounding%20DINO%20%7C%20SAM%202%20%7C%20CLIP-6A5ACD)
![Status](https://img.shields.io/badge/status-v1%20Complete%20%7C%20v2%20Graph%20DB%20In%20Progress-orange)

![Unified Room Point Cloud](docs/images/global_point_cloud.jpeg)

*Distinct colors represent globally aggregated 3D object instances, exported by `export_global_ply.py`.*

## Table of Contents

- [Per-Frame Stage Walkthrough (Frame 139)](#per-frame-stage-walkthrough-frame-139)
- [Overview](#overview)
- [Architecture & Pipeline Flow](#architecture--pipeline-flow)
- [Model Stack](#model-stack)
- [Pipeline Specifications & Thresholds](#pipeline-specifications--thresholds)
- [Running the Pipeline](#running-the-pipeline)
- [Roadmap (v2 — In Progress)](#roadmap-v2--in-progress)

### Per-Frame Stage Walkthrough (Frame 139)

| 2D Detection & Segmentation | 3D Per-Frame Instances |
|:---:|:---:|
| ![2D Detection & Segmentation](docs/images/frame139_2d_vis.jpeg) | ![3D Per-Frame Instances](docs/images/frame139_3d_instances.jpeg) |
| Grounding DINO boxes + SAM 2 masks (`mouse`, `laptop`, `table`, `book`, `pillow`, `backpack`) | Lifted 3D instance clouds with world-space centroids before global fusion |

## Overview

voxelIQ converts raw Record3D `.r3d` scans into globally consistent, deduplicated 3D object instances.
Per-frame open-vocabulary detection (Grounding DINO) and mask generation (SAM 2) are lifted into world-space point clouds using depth and camera poses.
Instances are then fused across frames using CLIP embedding similarity and spatial overlap.
The output is a clean object inventory ready for downstream spatial reasoning and scene-graph querying.

## Architecture & Pipeline Flow

```text
 Record3D .r3d scan
        │
        ▼
 r3d_preprocess.py            [CPU]   depth/confidence filtering, keyframe selection
        │
        ▼
 r3d_detect_segment.py        [GPU*]  Grounding DINO → SAM 2 → CLIP embeddings → 3D lifting
        │
        ▼
 r3d_global_aggregation.py    [CPU]   cross-frame instance fusion
        │
        ├──► consolidate_globals.py   [CPU]   optional cross-/same-label merge pass
        ├──► diagnose_merges.py       [CPU]   merge diagnostics
        └──► audit_global.py          [CPU]   global instance audit
        │
        ▼
 export_global_ply.py         [CPU]   colored global .ply export
        │
        ▼
 Visualization                [CPU]   visualize_all_2d.py
                                      visualize_all_3d_per_frame.py
                                      visualize_global_3d_interactive.py

 * GPU-capable (CUDA); falls back to CPU.
```

## Model Stack

> Upstream published numbers for the exact checkpoints in `r3d_detect_segment.py`. These are not voxelIQ evaluations.

| Stage | Model | Params | Published Benchmark | Why It's Here | Trade-off → Mitigation |
|---|---|---|---|---|---|
| **Detect** | `IDEA-Research/grounding-dino-base` | 232M | 52.5 AP, COCO zero-shot | Open-vocabulary: any text prompt works, with no fixed class list or training data | Overlapping or low-confidence boxes in cluttered scenes → box threshold `0.35`, NMS IoU `0.85` |
| **Segment** | `facebook/sam2.1-hiera-large` | 224.4M | 79.5 J&F (SA-V test), 39.5 FPS | Turns boxes into pixel-level masks, so less background depth leaks into the 3D lift | Slow on CPU; can fragment large planes (tables, walls) → `4 px` mask erosion |
| **Match** | `openai/clip-vit-large-patch14-336` | 428M | 76.6% zero-shot ImageNet top-1 (336px) | High-res appearance embeddings for cross-frame instance matching | 2D appearance only; can't separate identical objects → combined with `0.40` 3D spatial overlap |

**Footprint:** ~884M parameters across 3 models, all contained in a single stage (`r3d_detect_segment.py`). The 5 downstream stages run on pure CPU.

**Design principle:** appearance (CLIP) proposes matches, geometry (3D overlap) confirms them. Neither signal is trusted alone.

## Pipeline Specifications & Thresholds

- **Scale:** 3 foundation models · 6 core stages · 3 visualization modes
- **Compute split:** 1 GPU-capable stage (CPU fallback) · 5 pure-CPU downstream stages

| Parameter | Default |
|---|---|
| Depth confidence | `2` |
| Depth range | `0.3–6.0 m` |
| Keyframe selection | `0.15 m / 10°` |
| Box threshold | `0.35` |
| Text threshold | `0.25` |
| NMS IoU | `0.85` |
| Mask erosion | `4 px` |
| Min points per instance | `25` |
| Max instance extent | `3.0 m` |
| Global CLIP similarity | `0.82` |
| Spatial overlap | `0.40` |
| Radius | `0.05 m` |
| Consolidation (cross-label / same-label) | `0.70` / `0.60` |
| Point cap (stored / rendered) | `50,000` / `10,000` |

## Running the Pipeline

```bash
# Install
pip install -r requirements.txt
pip install matplotlib

# 1. Preprocess the Record3D scan
python r3d_preprocess.py

# 2. Detect + segment + lift to 3D
python r3d_detect_segment.py

# 3. Global aggregation
python r3d_global_aggregation.py

# 4. Optional consolidation
python consolidate_globals.py

# 5. Audit, diagnostics, export
python audit_global.py
python diagnose_merges.py
python export_global_ply.py

# 6. Visualization
python visualize_all_2d.py
python visualize_all_3d_per_frame.py
python visualize_global_3d_interactive.py
```

## Roadmap (v2 — In Progress)

- [ ] CPU-only scene graph construction (`on_top_of`, `supported_by`, `next_to`, `part_of`)
- [ ] Graph DB ingestion (e.g., Neo4j)
- [ ] Refined part-level merging
