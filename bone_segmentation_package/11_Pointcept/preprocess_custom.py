"""
Preprocessing Script for Custom Bone Dataset (S3DIS format)
Converts raw annotation files to Pointcept format (coord.npy, color.npy, segment.npy, instance.npy)

Classes: femur(0), tibia(1), clutter/background(2)
Areas: Area_1 ~ Area_5
"""

import os
import glob
import numpy as np

# Dataset paths
DATASET_ROOT = "/home/siton01/md0/crf/gspj/s3dis_data/s3dis/Stanford3dDataset_v1.2_Aligned_Version"
OUTPUT_ROOT = "/home/siton01/md0/crf/gspj/Pointcept/data/s3dis"

# Class definitions
classes = ["femur", "tibia", "clutter"]
class2label = {cls: i for i, cls in enumerate(classes)}


def parse_room(area, room, dataset_root, output_root):
    room_path = os.path.join(dataset_root, area, room)
    anno_dir = os.path.join(room_path, "Annotations")
    save_path = os.path.join(output_root, area, room)
    os.makedirs(save_path, exist_ok=True)

    # Check if already processed
    if os.path.isfile(os.path.join(save_path, "coord.npy")):
        print(f"Already processed: {area}/{room}, skipping.")
        return

    print(f"Processing: {area}/{room}")

    room_coords = []
    room_colors = []
    room_semantic_gt = []
    room_instance_gt = []

    object_path_list = sorted(glob.glob(os.path.join(anno_dir, "*.txt")))
    for object_id, object_path in enumerate(object_path_list):
        # Skip checkpoint files
        if "checkpoint" in object_path:
            continue

        object_name = os.path.basename(object_path).split("_")[0]
        try:
            obj = np.loadtxt(object_path)
        except Exception as e:
            print(f"  Warning: failed to load {object_path}: {e}")
            continue

        if obj.ndim == 1:
            obj = obj.reshape(1, -1)
        if obj.shape[1] < 6:
            print(f"  Warning: {object_path} has {obj.shape[1]} columns, expected 6")
            continue

        coords = obj[:, :3]
        colors = obj[:, 3:6]

        # Map class name: anything not in classes list → clutter
        class_name = object_name if object_name in classes else "clutter"
        semantic_gt = np.full((coords.shape[0], 1), class2label[class_name])
        instance_gt = np.full((coords.shape[0], 1), object_id)

        room_coords.append(coords)
        room_colors.append(colors)
        room_semantic_gt.append(semantic_gt)
        room_instance_gt.append(instance_gt)

    if len(room_coords) == 0:
        print(f"  Warning: no valid annotations in {area}/{room}")
        return

    room_coords = np.vstack(room_coords)
    room_colors = np.vstack(room_colors)
    room_semantic_gt = np.vstack(room_semantic_gt)
    room_instance_gt = np.vstack(room_instance_gt)

    # Shift coordinates so the minimum point is at origin
    xyz_min = np.min(room_coords, axis=0)
    room_coords -= xyz_min

    np.save(os.path.join(save_path, "coord.npy"), room_coords.astype(np.float32))
    np.save(os.path.join(save_path, "color.npy"), room_colors.astype(np.uint8))
    np.save(os.path.join(save_path, "segment.npy"), room_semantic_gt.astype(np.int16))
    np.save(os.path.join(save_path, "instance.npy"), room_instance_gt.astype(np.int16))
    print(f"  Saved {room_coords.shape[0]} points with {len(object_path_list)} objects")


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    areas = sorted([d for d in os.listdir(DATASET_ROOT)
                     if os.path.isdir(os.path.join(DATASET_ROOT, d)) and d.startswith("Area_")])
    print(f"Found areas: {areas}")

    for area in areas:
        area_dir = os.path.join(DATASET_ROOT, area)
        rooms = sorted([d for d in os.listdir(area_dir)
                        if os.path.isdir(os.path.join(area_dir, d)) and d.startswith("Room")])
        print(f"\n{area}: {len(rooms)} rooms")
        for room in rooms:
            parse_room(area, room, DATASET_ROOT, OUTPUT_ROOT)

    print("\nPreprocessing complete!")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Classes: {classes}")
    print(f"Label mapping: {class2label}")


if __name__ == "__main__":
    main()
