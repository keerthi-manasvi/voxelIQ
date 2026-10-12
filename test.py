import glob
import zipfile
from pathlib import Path
import numpy as np
import trimesh

# Absolute paths based on your WSL directory setup
BASE_DIR = Path("/mnt/c/Users/ADMIN/Documents/Manju/sdm_project/out_room1")
ZIP_PATH = Path("/mnt/c/Users/ADMIN/Downloads/file1.zip")

FRAMES_DIR = BASE_DIR / "frames"
IMG_OUT_DIR = BASE_DIR / "keyframe_images"
PLY_OUT_PATH = BASE_DIR / "combined_room.ply"

IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)

all_pts, all_cols = [], []
npz_files = sorted(FRAMES_DIR.glob("*.npz"))

print(f"Found {len(npz_files)} keyframes to process...")

# 1. Merge 3D Point Clouds & Extract Keyframe Images
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    for npz_path in npz_files:
        data = np.load(npz_path)
        
        # Collect 3D points & colors
        all_pts.append(data["points_world"])
        all_cols.append(data["colors"])
        
        # Extract corresponding JPEG
        frame_idx = int(data["frame_idx"])
        img_bytes = zf.read(f"rgbd/{frame_idx}.jpg")
        (IMG_OUT_DIR / f"keyframe_{frame_idx:06d}.jpg").write_bytes(img_bytes)

# 2. Export Combined PLY File
merged_cloud = trimesh.PointCloud(
    vertices=np.vstack(all_pts),
    colors=np.vstack(all_cols)
)
merged_cloud.export(PLY_OUT_PATH)

print(f"\nSuccess!")
print(f"1. Combined 3D PLY point cloud saved to: {PLY_OUT_PATH}")
print(f"2. Extracted {len(npz_files)} photos to: {IMG_OUT_DIR}")