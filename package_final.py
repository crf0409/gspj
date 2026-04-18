"""
Final packaging: deps, weights, point cloud predictions for all 9 models.
"""
import os, shutil, glob, subprocess
import numpy as np

BASE = "/home/siton01/md0/crf/gspj"
OUT = os.path.join(BASE, "model_package")
DATA_DIR = os.path.join(BASE, "Pointnet_Pointnet2_pytorch/data/bone_s3dis")
CLASS_COLORS = [(180,180,180), (255,0,0), (0,0,255)]  # BG, Femur, Tibia

def mkdir(p):
    os.makedirs(p, exist_ok=True)
    return p

def write_ply(filepath, xyz, pred_labels, gt_labels=None):
    n = len(xyz)
    colors = np.array([CLASS_COLORS[int(l)] for l in pred_labels], dtype=np.uint8)
    with open(filepath, 'w') as f:
        header = f"ply\nformat ascii 1.0\nelement vertex {n}\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        header += "property int pred_label\n"
        if gt_labels is not None:
            header += "property int gt_label\n"
        header += "end_header\n"
        f.write(header)
        for i in range(n):
            line = f"{xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} {colors[i,0]} {colors[i,1]} {colors[i,2]} {int(pred_labels[i])}"
            if gt_labels is not None:
                line += f" {int(gt_labels[i])}"
            f.write(line + "\n")
    print(f"    {os.path.basename(filepath)} ({n} pts)")

def load_area5():
    rooms = {}
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "Area_5_*.npy"))):
        name = os.path.splitext(os.path.basename(f))[0]
        data = np.load(f)
        rooms[name] = (data[:,:3], data[:,3:6], data[:,6].astype(int))
    return rooms

def copy_file(src, dst_dir, dst_name=None):
    dst = os.path.join(dst_dir, dst_name or os.path.basename(src))
    if os.path.isfile(src):
        shutil.copy2(src, dst)
        return True
    return False

# ============================================
print("=" * 50)
print("Packaging 9 models")
print("=" * 50)

if os.path.exists(OUT):
    shutil.rmtree(OUT)
rooms = load_area5()
print(f"Area_5: {len(rooms)} rooms\n")

# Global deps
mkdir(OUT)
r = subprocess.run(["pip", "freeze"], capture_output=True, text=True)
with open(os.path.join(OUT, "requirements_frozen.txt"), 'w') as f:
    f.write(r.stdout)

# ===== 1. PointNet++ =====
print("[1/9] PointNet++")
d = mkdir(os.path.join(OUT, "01_PointNet++"))
mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))
copy_file(os.path.join(BASE, "Pointnet_Pointnet2_pytorch/log/sem_seg/bone_pointnet2/checkpoints/best_model.pth"),
          os.path.join(d, "weights"))
for rn, (xyz, feat, gt) in rooms.items():
    pf = os.path.join(BASE, f"Pointnet_Pointnet2_pytorch/log/sem_seg/bone_pointnet2/pred_npy/{rn}_pred.npy")
    if os.path.isfile(pf):
        pred = np.load(pf)
        write_ply(os.path.join(pd, f"{rn}.ply"), xyz, pred, gt)

# ===== 2. KPConv =====
print("\n[2/9] KPConv")
d = mkdir(os.path.join(OUT, "02_KPConv"))
mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))
copy_file(os.path.join(BASE, "KPConv-PyTorch/results/Log_2026-03-27_13-52-37/checkpoints/current_chkp.tar"),
          os.path.join(d, "weights"), "best_model.tar")
copy_file(os.path.join(BASE, "KPConv-PyTorch/results/Log_2026-03-27_13-52-37/val_preds_200/Area_5.ply"),
          pd, "Area_5.ply")
print("    Area_5.ply (existing)")

# ===== 3-4-6. Pointcept models (SpUNet, PTv1, PTv3) =====
pmodels = [
    ("03_SpUNet", "bone-spunet"),
    ("04_PTv1", "bone-ptv1"),
    ("06_PTv3", "bone-ptv3-rpe"),
]
for i, (dirname, expname) in enumerate(pmodels):
    idx = [3,4,6][i]
    print(f"\n[{idx}/9] {dirname.split('_',1)[1]}")
    d = mkdir(os.path.join(OUT, dirname))
    mkdir(os.path.join(d, "weights"))
    pd = mkdir(os.path.join(d, "predictions"))
    copy_file(os.path.join(BASE, f"Pointcept/exp/s3dis/{expname}/model/model_best.pth"),
              os.path.join(d, "weights"))
    copy_file(os.path.join(BASE, "Pointcept/environment.yml"), d)
    pred_dir = os.path.join(BASE, f"Pointcept/exp/s3dis/{expname}/result")
    for rn, (xyz, feat, gt) in rooms.items():
        pname = rn.replace("Area_5_", "Area_5-")
        pf = os.path.join(pred_dir, f"{pname}_pred.npy")
        if os.path.isfile(pf):
            pred = np.load(pf)
            write_ply(os.path.join(pd, f"{rn}.ply"), xyz, pred, gt)

# ===== 5. PointNeXt =====
print("\n[5/9] PointNeXt")
d = mkdir(os.path.join(OUT, "05_PointNeXt"))
mkdir(os.path.join(d, "weights"))
mkdir(os.path.join(d, "predictions"))
ckpt = glob.glob(os.path.join(BASE, "PointNeXt/log/s3dis/*bone*/checkpoint/*best*.pth"))
if ckpt:
    copy_file(ckpt[0], os.path.join(d, "weights"), "best_model.pth")
copy_file(os.path.join(BASE, "PointNeXt/requirements.txt"), d)
with open(os.path.join(d, "predictions/NOTE.txt"), 'w') as f:
    f.write("Predictions not generated: PointNeXt requires compiled CUDA extensions (pointnet2_batch_cuda).\n"
            "To generate: cd PointNeXt && python setup.py install && run test with save_pred=True\n")
print("    (weight only, CUDA ext needed for inference)")

# ===== 7. RepSurf (lr0.012) =====
print("\n[7/9] RepSurf (sweep_lr0.012)")
d = mkdir(os.path.join(OUT, "07_RepSurf"))
mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))
copy_file(os.path.join(BASE, "RepSurf/segmentation/log/PointAnalysis/log/Bone/repsurf_sweep_lr0.012/checkpoints/model_best.pth"),
          os.path.join(d, "weights"))
vis_dir = os.path.join(BASE, "RepSurf/segmentation/log/PointAnalysis/log/Bone/repsurf_sweep_lr0.012/visual")
for rn, (xyz, feat, gt) in rooms.items():
    pred_txt = os.path.join(vis_dir, f"{rn}_pred.txt")
    if os.path.isfile(pred_txt):
        data = np.loadtxt(pred_txt)  # x y z r g b
        pred_xyz = data[:, :3]
        pred_color = data[:, 3:6].astype(int)
        # Map RepSurf color to label: check known color mapping
        # RepSurf uses LABEL2COLOR for S3DIS, but for bone 3-class it maps differently
        # Let's match by nearest point to recover pred labels
        # Actually for 3-class bone, label colors are: 0=[0,255,0], 1=[0,0,255], 2=[50,50,50]
        # Based on g_label2color in the bone context
        pred_labels = np.zeros(len(pred_color), dtype=int)
        for j in range(len(pred_color)):
            r, g, b = pred_color[j]
            if g > 200:     # [0,255,0] -> class 0 (femur)
                pred_labels[j] = 0
            elif b > 200:   # [0,0,255] -> class 1 (tibia)
                pred_labels[j] = 1
            else:           # [50,50,50] -> class 2 (background/clutter)
                pred_labels[j] = 2
        write_ply(os.path.join(pd, f"{rn}.ply"), pred_xyz, pred_labels, gt)

# ===== 8. Stratified Transformer (dpr0.1) =====
print("\n[8/9] Stratified Transformer (sweep_dpr0.1)")
d = mkdir(os.path.join(OUT, "08_StratifiedTransformer"))
mkdir(os.path.join(d, "weights"))
pd = mkdir(os.path.join(d, "predictions"))
copy_file(os.path.join(BASE, "Stratified-Transformer/runs/sweep_dpr0.1/model/model_best.pth"),
          os.path.join(d, "weights"))
copy_file(os.path.join(BASE, "Stratified-Transformer/requirements.txt"), d)
test_dir = os.path.join(BASE, "Stratified-Transformer/runs/sweep_dpr0.1/test_result")
for rn, (xyz, feat, gt) in rooms.items():
    # Find pred file: Area_5_Room_XX_47_pred.npy
    matches = glob.glob(os.path.join(test_dir, f"{rn}_*_pred.npy"))
    if matches:
        pred = np.load(matches[0])
        if len(pred) == len(xyz):
            write_ply(os.path.join(pd, f"{rn}.ply"), xyz, pred, gt)
        else:
            print(f"    Warning: {rn} size mismatch ({len(pred)} vs {len(xyz)})")

# ===== 9. OctFormer =====
print("\n[9/9] OctFormer")
d = mkdir(os.path.join(OUT, "09_OctFormer"))
mkdir(os.path.join(d, "weights"))
mkdir(os.path.join(d, "predictions"))
copy_file(os.path.join(BASE, "OctFormer/logs/bone/octformer/best_model.pth"),
          os.path.join(d, "weights"))
copy_file(os.path.join(BASE, "OctFormer/requirements.txt"), d)
copy_file(os.path.join(BASE, "OctFormer/configs/seg_bone.yaml"), d, "config.yaml")
with open(os.path.join(d, "predictions/NOTE.txt"), 'w') as f:
    f.write("Predictions not generated inline: OctFormer uses octree data format.\n"
            "To generate: cd OctFormer && python segmentation.py --config configs/seg_bone.yaml (set run: test)\n"
            "Note: OctFormer mIoU on bone ~60%, lowest among all models.\n")
print("    (weight only, octree data format needed)")

# ===== ZIP =====
print("\n" + "=" * 50)
print("Creating ZIP...")
zip_path = os.path.join(BASE, "model_package")
shutil.make_archive(zip_path, 'zip', BASE, "model_package")
sz = os.path.getsize(zip_path + ".zip") / 1e6
print(f"Done! model_package.zip ({sz:.1f} MB)")

# Summary
print("\n" + "=" * 50)
print("Package contents:")
for dd in sorted(os.listdir(OUT)):
    full = os.path.join(OUT, dd)
    if os.path.isdir(full):
        w = len(os.listdir(os.path.join(full, "weights"))) if os.path.isdir(os.path.join(full, "weights")) else 0
        p = len([f for f in os.listdir(os.path.join(full, "predictions")) if f.endswith('.ply')]) if os.path.isdir(os.path.join(full, "predictions")) else 0
        print(f"  {dd}: {w} weight(s), {p} prediction PLY(s)")
print("=" * 50)
