"""
Convert Pointcept bone dataset to OctFormer NPZ format.

Pointcept format (source):
  Area_X/Room_Y/coord.npy (N,3 float32)
  Area_X/Room_Y/color.npy (N,3 uint8)
  Area_X/Room_Y/segment.npy (N,1 int16)

OctFormer format (target):
  bone.npz/train/Area_X_Room_Y.npz
  Keys: points (N,3), normals (N,3), colors (N,3), labels (N,)
"""

import os
import numpy as np
import open3d as o3d
from pathlib import Path


def compute_normals(points, k=30):
    """Compute normals using Open3D's estimate_normals."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))
    pcd.orient_normals_consistent_tangent_plane(k=k)
    normals = np.asarray(pcd.normals).astype(np.float32)
    return normals


def convert():
    src_root = Path('/home/siton01/md0/crf/gspj/Pointcept/data/s3dis')
    out_root = Path('/home/siton01/md0/crf/gspj/OctFormer/data/bone.npz/train')
    out_root.mkdir(parents=True, exist_ok=True)

    test_area = 5
    train_list = []
    val_list = []

    areas = sorted([d for d in src_root.iterdir() if d.name.startswith('Area_')])
    for area in areas:
        rooms = sorted([r for r in area.iterdir() if r.is_dir()])
        for room in rooms:
            name = f"{area.name}_{room.name}"
            print(f"Processing {name}...")

            coord = np.load(room / 'coord.npy').astype(np.float32)
            color = np.load(room / 'color.npy').astype(np.float32)
            segment = np.load(room / 'segment.npy').astype(np.int32).squeeze()

            # Compute normals
            normals = compute_normals(coord)

            # Save NPZ
            out_file = out_root / f"{name}.npz"
            np.savez(out_file,
                     points=coord,
                     normals=normals,
                     colors=color,
                     labels=segment)
            print(f"  Saved {out_file} ({coord.shape[0]} points)")

            if f'Area_{test_area}' in area.name:
                val_list.append(name)
            else:
                train_list.append(name)

    # Write filelists
    list_dir = Path('/home/siton01/md0/crf/gspj/OctFormer/data/bone.npz')
    with open(list_dir / 'bone_train.txt', 'w') as f:
        for name in sorted(train_list):
            f.write(f"train/{name}.npz\n")
    with open(list_dir / 'bone_val.txt', 'w') as f:
        for name in sorted(val_list):
            f.write(f"train/{name}.npz\n")

    print(f"\nDone! Train: {len(train_list)}, Val: {len(val_list)}")
    print(f"Data: {out_root}")
    print(f"Lists: {list_dir}")


if __name__ == '__main__':
    convert()
