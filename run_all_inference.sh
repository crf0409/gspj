#!/bin/bash
# Run inference for 5 models that need predictions
BASE="/home/siton01/md0/crf/gspj"

echo "========================================="
echo "Running inference for 5 models"
echo "========================================="

# 1. PointNet++ (bone-specific)
echo ""
echo ">>> [1/5] PointNet++"
cd $BASE/Pointnet_Pointnet2_pytorch
python3 -c "
import sys, os, glob, torch, numpy as np, importlib
sys.path.insert(0, 'models')

NUM_CLASSES = 3
num_point = 4096
block_size = 1.0

model_mod = importlib.import_module('pointnet2_sem_seg')
model = model_mod.get_model(NUM_CLASSES).cuda()
ckpt = torch.load('log/sem_seg/bone_pointnet2/checkpoints/best_model.pth', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

os.makedirs('log/sem_seg/bone_pointnet2/pred_npy', exist_ok=True)
rooms = sorted(glob.glob('data/bone_s3dis/Area_5_*.npy'))
for rf in rooms:
    rname = os.path.splitext(os.path.basename(rf))[0]
    data = np.load(rf)  # (N,7): x,y,z,r,g,b,label
    N = len(data)
    xyz = data[:,:3]
    coord_max = np.max(xyz, axis=0)

    vote_pool = np.zeros((N, NUM_CLASSES))
    for _ in range(5):
        idx = np.random.choice(N, num_point, replace=(N < num_point))
        selected = data[idx].copy()
        # Prepare 9 features like training
        feat = np.zeros((num_point, 9))
        feat[:, 0:3] = selected[:, 0:3]  # xyz
        feat[:, 3:6] = selected[:, 3:6] / 255.0  # rgb normalized
        feat[:, 6] = selected[:, 0] / coord_max[0]  # x_norm
        feat[:, 7] = selected[:, 1] / coord_max[1]  # y_norm
        feat[:, 8] = selected[:, 2] / coord_max[2]  # z_norm
        inp = torch.from_numpy(feat.T[np.newaxis]).float().cuda()  # (1, 9, N)
        with torch.no_grad():
            pred, _ = model(inp)
        pred = pred.cpu().numpy().squeeze()  # (num_point, NUM_CLASSES)
        vote_pool[idx] += pred
    pred_label = np.argmax(vote_pool, axis=1)
    np.save(f'log/sem_seg/bone_pointnet2/pred_npy/{rname}_pred.npy', pred_label)
    print(f'  {rname}: {N} points')
print('PointNet++ done')
" 2>&1 || echo "  PointNet++ FAILED"

# 2. RepSurf (lr0.012)
echo ""
echo ">>> [2/5] RepSurf (lr0.012)"
cd $BASE/RepSurf/segmentation
export PYTHONPATH=./
export TORCH_CUDA_ARCH_LIST="8.6"
python3 tool/test_s3dis.py \
    --log_dir repsurf_sweep_lr0.012 \
    --dataset Bone --test_area 5 --gpu_id 0 \
    --model repsurf.repsurf_umb_ssg --visual \
    --batch_size_test 32 2>&1 || echo "  RepSurf FAILED"

# 3. Stratified Transformer (dpr0.1)
echo ""
echo ">>> [3/5] Stratified Transformer (dpr0.1)"
cd $BASE/Stratified-Transformer
set -f
python3 test.py --config config/bone/bone_stratified_transformer.yaml \
    model_path runs/sweep_dpr0.1/model/model_best.pth \
    save_folder runs/sweep_dpr0.1/test_result \
    test_gpu [0] 2>&1 || echo "  Stratified FAILED"
set +f

# 4. OctFormer
echo ""
echo ">>> [4/5] OctFormer"
cd $BASE/OctFormer
sed 's/run: train/run: test/' configs/seg_bone.yaml > configs/seg_bone_test.yaml
python3 segmentation.py --config configs/seg_bone_test.yaml 2>&1 || echo "  OctFormer FAILED"
rm -f configs/seg_bone_test.yaml

# 5. PointNeXt
echo ""
echo ">>> [5/5] PointNeXt"
cd $BASE/PointNeXt
CKPT="log/s3dis/s3dis-train-pointnext-s-bone-ngpus1-20260324-190744-MZGWeELtt6rLy2XJguZptg/checkpoint/s3dis-train-pointnext-s-bone-ngpus1-20260324-190744-MZGWeELtt6rLy2XJguZptg_ckpt_best.pth"
python3 examples/segmentation/main.py \
    --cfg cfgs/s3dis/pointnext-s-bone.yaml \
    mode=test save_pred=True \
    pretrained_path=$CKPT 2>&1 || echo "  PointNeXt FAILED"

echo ""
echo "========================================="
echo "All inference completed at $(date)"
echo "========================================="
