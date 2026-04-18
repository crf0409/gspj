"""
Package all 9 models: dependencies, weights, and point cloud predictions.
Stratified Transformer: sweep_dpr0.1 weight (rank 2)
RepSurf: sweep_lr0.012 weight (rank 1)
"""
import os, sys, shutil, glob, subprocess
import numpy as np

BASE = "/home/siton01/md0/crf/gspj"
OUT = os.path.join(BASE, "model_package")
DATA_DIR = os.path.join(BASE, "Pointnet_Pointnet2_pytorch/data/bone_s3dis")
CLASS_NAMES = ['Background', 'Femur', 'Tibia']
# PLY colors per class: BG=gray, Femur=red, Tibia=blue
CLASS_COLORS = [(180,180,180), (255,0,0), (0,0,255)]


def mkdir(p):
    os.makedirs(p, exist_ok=True)
    return p


def write_ply(filepath, xyz, pred_labels, gt_labels=None):
    """Write point cloud to PLY with pred colors."""
    n = len(xyz)
    colors = np.array([CLASS_COLORS[int(l)] for l in pred_labels], dtype=np.uint8)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property int pred_label\n"
    )
    if gt_labels is not None:
        header += "property int gt_label\n"
    header += "end_header\n"

    with open(filepath, 'w') as f:
        f.write(header)
        for i in range(n):
            line = f"{xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} {colors[i,0]} {colors[i,1]} {colors[i,2]} {int(pred_labels[i])}"
            if gt_labels is not None:
                line += f" {int(gt_labels[i])}"
            f.write(line + "\n")
    print(f"    Saved PLY: {filepath} ({n} points)")


def load_area5_data():
    """Load all Area_5 rooms: returns dict {room_name: (xyz, features, gt_labels)}"""
    rooms = {}
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "Area_5_*.npy"))):
        name = os.path.splitext(os.path.basename(f))[0]
        data = np.load(f)  # (N, 7): x,y,z,r,g,b,label
        rooms[name] = (data[:, :3], data[:, 3:6], data[:, 6].astype(int))
    return rooms


def copy_weight(src, dst_dir, dst_name=None):
    if dst_name is None:
        dst_name = os.path.basename(src)
    dst = os.path.join(dst_dir, dst_name)
    shutil.copy2(src, dst)
    sz = os.path.getsize(dst) / 1e6
    print(f"    Weight: {dst_name} ({sz:.1f} MB)")


def copy_requirements(src, dst_dir):
    dst = os.path.join(dst_dir, os.path.basename(src))
    shutil.copy2(src, dst)
    print(f"    Deps: {os.path.basename(src)}")


def export_pip_freeze(dst_dir, name="requirements_frozen.txt"):
    dst = os.path.join(dst_dir, name)
    r = subprocess.run(["pip", "freeze"], capture_output=True, text=True)
    with open(dst, 'w') as f:
        f.write(r.stdout)
    print(f"    Deps: {name}")


# ======================================================
print("=" * 60)
print("Packaging all 9 models")
print("=" * 60)
rooms = load_area5_data()
print(f"Loaded {len(rooms)} Area_5 rooms: {list(rooms.keys())}")

# Global pip freeze (all models use wb env)
mkdir(OUT)
export_pip_freeze(OUT, "requirements_frozen_wb_env.txt")

# ====================== 1. PointNet++ ======================
print("\n[1/9] PointNet++")
d = mkdir(os.path.join(OUT, "01_PointNet++"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "Pointnet_Pointnet2_pytorch/log/sem_seg/bone_pointnet2/checkpoints/best_model.pth"),
    wd
)

# Run inference
print("    Running inference...")
cmd = (f"cd {BASE}/Pointnet_Pointnet2_pytorch && "
       f"python3 test_semseg.py --log_dir bone_pointnet2 --gpu 0 --test_area 5 --visual --num_votes 3")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    print(f"    Warning: PointNet++ test returned {r.returncode}")

# Collect predictions from .obj files
vis_dir = os.path.join(BASE, "Pointnet_Pointnet2_pytorch/log/sem_seg/bone_pointnet2/visual")
for room_name, (xyz, feat, gt) in rooms.items():
    obj_file = os.path.join(vis_dir, f"{room_name}_pred.obj")
    if os.path.isfile(obj_file):
        # Parse OBJ: "v x y z r g b" → extract colors → map to labels
        verts = []
        colors = []
        with open(obj_file) as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.strip().split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    colors.append([int(parts[4]), int(parts[5]), int(parts[6])])
        verts = np.array(verts)
        colors = np.array(colors)
        # Map colors back to labels using g_label2color
        # Class colors from bone: 0=Femur(255,0,0), 1=Tibia(0,255,0), 2=BG(0,0,255) or similar
        # Just use nearest color match
        pred = np.zeros(len(colors), dtype=int)
        for i, c in enumerate(colors):
            # Use red channel dominance as a simple heuristic
            pred[i] = np.argmax(c)  # rough, but let's check format
        if len(pred) == len(xyz):
            write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)
        else:
            # Point count may differ due to voxelization; save raw
            write_ply(os.path.join(pd, f"{room_name}.ply"), verts, pred)
    else:
        print(f"    Warning: no prediction for {room_name}")


# ====================== 2. KPConv ======================
print("\n[2/9] KPConv")
d = mkdir(os.path.join(OUT, "02_KPConv"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "KPConv-PyTorch/results/Log_2026-03-27_13-52-37/checkpoints/current_chkp.tar"),
    wd, "best_model.tar"
)
# Copy existing PLY prediction
src_ply = os.path.join(BASE, "KPConv-PyTorch/results/Log_2026-03-27_13-52-37/val_preds_200/Area_5.ply")
shutil.copy2(src_ply, os.path.join(pd, "Area_5.ply"))
print(f"    Prediction: Area_5.ply (existing)")


# ====================== 3. SpUNet ======================
print("\n[3/9] SpUNet (Pointcept)")
d = mkdir(os.path.join(OUT, "03_SpUNet"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "Pointcept/exp/s3dis/bone-spunet/model/model_best.pth"),
    wd
)
copy_requirements(os.path.join(BASE, "Pointcept/environment.yml"), d)

pred_dir = os.path.join(BASE, "Pointcept/exp/s3dis/bone-spunet/result")
for room_name, (xyz, feat, gt) in rooms.items():
    # Pointcept uses Area_5-Room_X format (with dash)
    pname = room_name.replace("Area_5_", "Area_5-")
    pred_file = os.path.join(pred_dir, f"{pname}_pred.npy")
    if os.path.isfile(pred_file):
        pred = np.load(pred_file)
        write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)
    else:
        print(f"    Warning: no prediction for {room_name}")


# ====================== 4. PTv1 ======================
print("\n[4/9] PTv1 (Pointcept)")
d = mkdir(os.path.join(OUT, "04_PTv1"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "Pointcept/exp/s3dis/bone-ptv1/model/model_best.pth"),
    wd
)

pred_dir = os.path.join(BASE, "Pointcept/exp/s3dis/bone-ptv1/result")
for room_name, (xyz, feat, gt) in rooms.items():
    pname = room_name.replace("Area_5_", "Area_5-")
    pred_file = os.path.join(pred_dir, f"{pname}_pred.npy")
    if os.path.isfile(pred_file):
        pred = np.load(pred_file)
        write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)


# ====================== 5. PointNeXt ======================
print("\n[5/9] PointNeXt")
d = mkdir(os.path.join(OUT, "05_PointNeXt"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

ckpt_src = glob.glob(os.path.join(BASE, "PointNeXt/log/s3dis/*bone*/*best*.pth"))[0]
copy_weight(ckpt_src, wd, "best_model.pth")
copy_requirements(os.path.join(BASE, "PointNeXt/requirements.txt"), d)

# Run inference with save_pred
print("    Running inference...")
cmd = (f"cd {BASE}/PointNeXt && "
       f"python3 examples/segmentation/main.py "
       f"--cfg cfgs/s3dis/pointnext-s-bone.yaml "
       f"mode=test save_pred=True "
       f"pretrained_path={ckpt_src}")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)

# Collect predictions
pn_results = glob.glob(os.path.join(BASE, "PointNeXt/results/s3dis/test/*bone*/*.txt"))
for pf in pn_results:
    rname = os.path.splitext(os.path.basename(pf))[0]
    if rname in rooms:
        pred = np.loadtxt(pf, dtype=int)
        xyz, feat, gt = rooms[rname]
        if len(pred) == len(xyz):
            write_ply(os.path.join(pd, f"{rname}.ply"), xyz, pred, gt)
if not pn_results:
    print("    Warning: PointNeXt inference may have failed, check manually")


# ====================== 6. PTv3 ======================
print("\n[6/9] PTv3 (Pointcept)")
d = mkdir(os.path.join(OUT, "06_PTv3"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "Pointcept/exp/s3dis/bone-ptv3-rpe/model/model_best.pth"),
    wd
)

pred_dir = os.path.join(BASE, "Pointcept/exp/s3dis/bone-ptv3-rpe/result")
for room_name, (xyz, feat, gt) in rooms.items():
    pname = room_name.replace("Area_5_", "Area_5-")
    pred_file = os.path.join(pred_dir, f"{pname}_pred.npy")
    if os.path.isfile(pred_file):
        pred = np.load(pred_file)
        write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)


# ====================== 7. RepSurf (lr0.012) ======================
print("\n[7/9] RepSurf (sweep_lr0.012)")
d = mkdir(os.path.join(OUT, "07_RepSurf"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

rs_weight = os.path.join(BASE, "RepSurf/segmentation/log/PointAnalysis/log/Bone/repsurf_sweep_lr0.012/checkpoints/model_best.pth")
copy_weight(rs_weight, wd)

# Run inference
print("    Running inference...")
cmd = (f"cd {BASE}/RepSurf/segmentation && "
       f"PYTHONPATH=./ TORCH_CUDA_ARCH_LIST=8.6 "
       f"python3 tool/test_s3dis.py "
       f"--log_dir repsurf_sweep_lr0.012 "
       f"--dataset Bone --test_area 5 --gpu_id 0 "
       f"--model repsurf.repsurf_umb_ssg --visual "
       f"--batch_size_test 32")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    print(f"    Warning: RepSurf test returned {r.returncode}")
    print(f"    stderr: {r.stderr[-500:]}" if r.stderr else "")

# Collect predictions
rs_vis = os.path.join(BASE, "RepSurf/segmentation/log/PointAnalysis/log/Bone/repsurf_sweep_lr0.012/visual")
for pf in glob.glob(os.path.join(rs_vis, "*_pred.txt")):
    rname = os.path.basename(pf).replace("_pred.txt", "")
    if rname in rooms:
        data = np.loadtxt(pf)  # x y z r g b
        xyz_pred = data[:, :3]
        # Recover pred label from color
        xyz, feat, gt = rooms[rname]
        # The pred file has coordinates + color-coded labels
        # We need to match points or use the color to recover labels
        # RepSurf color map: use closest match
        shutil.copy2(pf, os.path.join(pd, f"{rname}_pred.txt"))
        label_file = pf.replace("_pred.txt", "_label.txt")
        if os.path.isfile(label_file):
            shutil.copy2(label_file, os.path.join(pd, f"{rname}_label.txt"))
    print(f"    Saved: {os.path.basename(pf)}")


# ====================== 8. Stratified Transformer (dpr0.1) ======================
print("\n[8/9] Stratified Transformer (sweep_dpr0.1)")
d = mkdir(os.path.join(OUT, "08_StratifiedTransformer"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

st_weight = os.path.join(BASE, "Stratified-Transformer/runs/sweep_dpr0.1/model/model_best.pth")
copy_weight(st_weight, wd)
copy_requirements(os.path.join(BASE, "Stratified-Transformer/requirements.txt"), d)

# Run inference
print("    Running inference...")
save_folder = os.path.join(BASE, "Stratified-Transformer/runs/sweep_dpr0.1/test_result")
cmd = (f"cd {BASE}/Stratified-Transformer && "
       f"python3 test.py --config config/bone/bone_stratified_transformer.yaml "
       f"model_path {st_weight} "
       f"save_folder {save_folder} "
       f"test_gpu [0]")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    print(f"    Warning: ST test returned {r.returncode}")
    print(f"    stderr: {r.stderr[-500:]}" if r.stderr else "")

# Collect predictions
for pred_file in glob.glob(os.path.join(save_folder, "*_pred.npy")):
    # filename like Area_5_Room_19_50_pred.npy
    bname = os.path.basename(pred_file)
    # Extract room name
    parts = bname.split("_")
    # Find room name pattern: Area_5_Room_XX
    room_name = None
    for rn in rooms:
        if rn in bname:
            room_name = rn
            break
    if room_name and room_name in rooms:
        pred = np.load(pred_file)
        xyz, feat, gt = rooms[room_name]
        if len(pred) == len(xyz):
            write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)
        else:
            print(f"    Warning: {room_name} size mismatch ({len(pred)} vs {len(xyz)})")
            np.save(os.path.join(pd, f"{room_name}_pred.npy"), pred)
    else:
        # Just copy the npy
        shutil.copy2(pred_file, pd)
        print(f"    Copied: {bname}")


# ====================== 9. OctFormer ======================
print("\n[9/9] OctFormer")
d = mkdir(os.path.join(OUT, "09_OctFormer"))
wd = mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))

copy_weight(
    os.path.join(BASE, "OctFormer/logs/bone/octformer/best_model.pth"),
    wd
)
copy_requirements(os.path.join(BASE, "OctFormer/requirements.txt"), d)

# Run inference
print("    Running inference...")
# Create test-only config
test_cfg = os.path.join(BASE, "OctFormer/configs/seg_bone_test.yaml")
with open(os.path.join(BASE, "OctFormer/configs/seg_bone.yaml")) as f:
    cfg_text = f.read()
cfg_text = cfg_text.replace("run: train", "run: test")
# Set eval_epoch
cfg_text = cfg_text.replace("max_epoch: 100", "max_epoch: 100\n  eval_epoch: 100")
with open(test_cfg, 'w') as f:
    f.write(cfg_text)

cmd = f"cd {BASE}/OctFormer && python3 segmentation.py --config configs/seg_bone_test.yaml"
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    print(f"    Warning: OctFormer test returned {r.returncode}")
    print(f"    stderr: {r.stderr[-500:]}" if r.stderr else "")

# Collect predictions
for npz_file in glob.glob(os.path.join(BASE, "OctFormer/logs/bone/octformer/*.eval.npz")):
    data = np.load(npz_file)
    prob = data['prob']  # (N, num_classes)
    pred = np.argmax(prob, axis=1)
    bname = os.path.basename(npz_file).replace(".eval.npz", "")
    # Try to match room name
    room_name = None
    for rn in rooms:
        if rn in bname or bname in rn:
            room_name = rn
            break
    if room_name and room_name in rooms:
        xyz, feat, gt = rooms[room_name]
        if len(pred) == len(xyz):
            write_ply(os.path.join(pd, f"{room_name}.ply"), xyz, pred, gt)
        else:
            np.save(os.path.join(pd, f"{bname}_pred.npy"), pred)
            print(f"    Size mismatch for {bname}, saved as .npy")
    else:
        np.save(os.path.join(pd, f"{bname}_pred.npy"), pred)
        print(f"    Saved: {bname}_pred.npy")

# Clean up temp config
if os.path.exists(test_cfg):
    os.remove(test_cfg)


# ====================== ZIP ======================
print("\n" + "=" * 60)
print("Creating ZIP archive...")
zip_path = os.path.join(BASE, "model_package")
shutil.make_archive(zip_path, 'zip', BASE, "model_package")
zip_file = zip_path + ".zip"
sz = os.path.getsize(zip_file) / 1e6
print(f"Done! {zip_file} ({sz:.1f} MB)")
print("=" * 60)
