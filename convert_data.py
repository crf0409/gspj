"""
Convert Pointcept bone dataset to PointNet++ and KPConv formats.

Pointcept format (source):
  data/s3dis/Area_X/Room_Y/coord.npy (N,3 float32)
  data/s3dis/Area_X/Room_Y/color.npy (N,3 uint8)
  data/s3dis/Area_X/Room_Y/segment.npy (N,1 int16)

PointNet++ format (target):
  data/pointnet2_data/Area_X_Room_Y.npy (N,7 float64: x,y,z,r,g,b,label)

KPConv format (target):
  data/kpconv_data/original_ply/Area_X.ply (merged per area: x,y,z,red,green,blue,class)
"""

import os
import numpy as np

# Try to use plyfile for KPConv ply format
try:
    from ply_file_writer import write_ply
except ImportError:
    pass


def write_ply_simple(filename, points, colors, labels):
    """Write a simple PLY file with x,y,z,red,green,blue,class fields."""
    n = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property int class\n"
        "end_header\n"
    )

    with open(filename, 'wb') as f:
        f.write(header.encode('ascii'))
        for i in range(n):
            f.write(np.float32(points[i, 0]).tobytes())
            f.write(np.float32(points[i, 1]).tobytes())
            f.write(np.float32(points[i, 2]).tobytes())
            f.write(np.uint8(colors[i, 0]).tobytes())
            f.write(np.uint8(colors[i, 1]).tobytes())
            f.write(np.uint8(colors[i, 2]).tobytes())
            f.write(np.int32(labels[i]).tobytes())


def write_ply_fast(filename, points, colors, labels):
    """Write PLY file using structured numpy array for speed."""
    n = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property int class\n"
        "end_header\n"
    )

    dtype = np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ('class', '<i4')
    ])
    arr = np.empty(n, dtype=dtype)
    arr['x'] = points[:, 0]
    arr['y'] = points[:, 1]
    arr['z'] = points[:, 2]
    arr['red'] = colors[:, 0]
    arr['green'] = colors[:, 1]
    arr['blue'] = colors[:, 2]
    arr['class'] = labels.flatten()

    with open(filename, 'wb') as f:
        f.write(header.encode('ascii'))
        arr.tofile(f)


def convert():
    src_root = '/home/siton01/md0/crf/gspj/Pointcept/data/s3dis'
    pn2_root = '/home/siton01/md0/crf/gspj/Pointnet_Pointnet2_pytorch/data/bone_s3dis'
    kpc_root = '/home/siton01/md0/crf/gspj/KPConv-PyTorch/data/bone_s3dis/original_ply'

    os.makedirs(pn2_root, exist_ok=True)
    os.makedirs(kpc_root, exist_ok=True)

    areas = sorted([d for d in os.listdir(src_root) if d.startswith('Area_')])
    print(f"Found areas: {areas}")

    for area in areas:
        area_path = os.path.join(src_root, area)
        rooms = sorted(os.listdir(area_path))

        # For KPConv: merge all rooms into one area file
        all_points = []
        all_colors = []
        all_labels = []

        for room in rooms:
            room_path = os.path.join(area_path, room)
            coord = np.load(os.path.join(room_path, 'coord.npy')).astype(np.float64)  # (N,3)
            color = np.load(os.path.join(room_path, 'color.npy')).astype(np.float64)   # (N,3) uint8
            segment = np.load(os.path.join(room_path, 'segment.npy')).astype(np.float64)  # (N,1)

            # PointNet++ format: N x 7 (x,y,z,r,g,b,label)
            data_pn2 = np.concatenate([coord, color, segment], axis=1)  # (N, 7)
            pn2_file = os.path.join(pn2_root, f'{area}_{room}.npy')
            np.save(pn2_file, data_pn2)
            print(f"  PointNet++: saved {pn2_file} shape={data_pn2.shape}")

            # Accumulate for KPConv
            all_points.append(coord.astype(np.float32))
            all_colors.append(np.load(os.path.join(room_path, 'color.npy')))  # keep uint8
            all_labels.append(np.load(os.path.join(room_path, 'segment.npy')).astype(np.int32))

        # KPConv: write merged ply
        merged_points = np.concatenate(all_points, axis=0)
        merged_colors = np.concatenate(all_colors, axis=0)
        merged_labels = np.concatenate(all_labels, axis=0)

        ply_file = os.path.join(kpc_root, f'{area}.ply')
        write_ply_fast(ply_file, merged_points, merged_colors, merged_labels)
        print(f"  KPConv: saved {ply_file} with {merged_points.shape[0]} points")

    print("\nDone! Data converted successfully.")
    print(f"  PointNet++ data: {pn2_root}")
    print(f"  KPConv data:     {kpc_root}")


if __name__ == '__main__':
    convert()
