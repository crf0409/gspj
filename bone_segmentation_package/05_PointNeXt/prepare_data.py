"""
Prepare custom bone dataset for PointNeXt.
Converts existing preprocessed _point.npy and _sem_label.npy files
into the single .npy format expected by PointNeXt (N x 7: x,y,z,r,g,b,label).
"""
import os
import numpy as np

SRC_DIR = "/home/siton01/md0/crf/gspj/s3dis_data/s3dis/s3dis_data"
DST_DIR = "/home/siton01/md0/crf/gspj/PointNeXt/data/S3DIS/s3disfull/raw"

os.makedirs(DST_DIR, exist_ok=True)

# Find all point files
point_files = sorted([f for f in os.listdir(SRC_DIR) if f.endswith("_point.npy")])

for pf in point_files:
    prefix = pf.replace("_point.npy", "")
    label_file = prefix + "_sem_label.npy"

    point_path = os.path.join(SRC_DIR, pf)
    label_path = os.path.join(SRC_DIR, label_file)

    if not os.path.exists(label_path):
        print(f"Warning: no label file for {prefix}, skipping")
        continue

    points = np.load(point_path)  # (N, 6): x,y,z,r,g,b
    labels = np.load(label_path)  # (N,)

    # Combine into (N, 7)
    data = np.column_stack([points, labels.reshape(-1, 1)])
    out_path = os.path.join(DST_DIR, prefix + ".npy")
    np.save(out_path, data.astype(np.float32))
    print(f"Saved: {out_path} ({data.shape[0]} points)")

print(f"\nDone! {len(point_files)} files saved to {DST_DIR}")
