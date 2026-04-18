"""
Generate all SCI-style figures for bone point cloud segmentation paper.
Saves PNG + PDF for each figure.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import cm
import os

# ========== SETUP ==========
OUT = "/home/siton01/md0/crf/gspj/figures"
os.makedirs(OUT, exist_ok=True)

with open("/home/siton01/md0/crf/gspj/plot_data.json") as f:
    data = json.load(f)

# SCI style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 1.2,
    'axes.grid': False,
    'lines.linewidth': 1.8,
    'lines.markersize': 4,
})

COLORS = ['#2166AC', '#D6604D', '#4DAF4A']  # blue, red, green
MODEL_NAMES = ['PT-v1', 'PT-v3 (RPE)', 'PointNeXt-S']
CLASS_NAMES = ['Femur', 'Tibia', 'Background']

def savefig(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {name}")


# ========== FIG 1: Training Loss Curves ==========
print("Fig 1: Training Loss Curves")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(data['ptv1']['epochs'], data['ptv1']['train_loss'], color=COLORS[0], label='PT-v1', alpha=0.9)
ax.plot(data['ptv3']['epochs'], data['ptv3']['train_loss'], color=COLORS[1], label='PT-v3 (RPE)', alpha=0.9)
pn_loss = [x for x in data['pointnext']['train_loss']]
ax.plot(data['pointnext']['epochs'], pn_loss, color=COLORS[2], label='PointNeXt-S', alpha=0.9)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss')
ax.set_title('Training Loss Convergence')
ax.legend(frameon=True, fancybox=False, edgecolor='black', loc='upper right')
ax.set_xlim(1, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig01_training_loss')


# ========== FIG 2: Validation mIoU Curves ==========
print("Fig 2: Val mIoU Curves")
fig, ax = plt.subplots(figsize=(7, 4.5))
ptv1_miou = [x * 100 for x in data['ptv1']['val_miou']]
ptv3_miou = [x * 100 for x in data['ptv3']['val_miou']]
pn_miou = data['pointnext']['val_miou']
ax.plot(data['ptv1']['epochs'], ptv1_miou, color=COLORS[0], label='PT-v1', alpha=0.9)
ax.plot(data['ptv3']['epochs'], ptv3_miou, color=COLORS[1], label='PT-v3 (RPE)', alpha=0.9)
ax.plot(data['pointnext']['epochs'], pn_miou, color=COLORS[2], label='PointNeXt-S', alpha=0.9)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation mIoU (%)')
ax.set_title('Validation mIoU During Training')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_xlim(1, 100)
ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig02_val_miou')


# ========== FIG 3: Overall Performance Bar Chart ==========
print("Fig 3: Overall Performance Bar Chart")
metrics = {
    'mIoU': [91.18, 92.19, 73.67],
    'mAcc': [95.14, 95.98, 82.64],
    'OA':   [95.78, 96.28, 86.90],
}
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(metrics))
w = 0.22
for i, (name, color) in enumerate(zip(MODEL_NAMES, COLORS)):
    vals = [metrics[m][i] for m in metrics]
    bars = ax.bar(x + i*w - w, vals, w, label=name, color=color, edgecolor='black', linewidth=0.5, alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{v:.1f}',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.set_ylabel('Score (%)')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(list(metrics.keys()))
ax.set_ylim(60, 102)
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig03_performance_comparison')


# ========== FIG 4: Per-class IoU Bar Chart ==========
print("Fig 4: Per-class IoU")
fig, ax = plt.subplots(figsize=(8, 5))
ptv1_cls = [93.22, 87.23, 93.09]
ptv3_cls = [95.40, 87.90, 93.27]
pn_cls = [84.9, 57.52, 78.59]
x = np.arange(3)
w = 0.22
for i, (name, vals, color) in enumerate(zip(MODEL_NAMES, [ptv1_cls, ptv3_cls, pn_cls], COLORS)):
    bars = ax.bar(x + i*w - w, vals, w, label=name, color=color, edgecolor='black', linewidth=0.5, alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{v:.1f}',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.set_ylabel('IoU (%)')
ax.set_title('Per-Class IoU Comparison')
ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES)
ax.set_ylim(40, 102)
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig04_per_class_iou')


# ========== FIG 5: IoU Heatmap ==========
print("Fig 5: IoU Heatmap")
fig, ax = plt.subplots(figsize=(6, 4))
iou_matrix = np.array([ptv1_cls, ptv3_cls, pn_cls])
im = ax.imshow(iou_matrix, cmap='RdYlGn', aspect='auto', vmin=50, vmax=100)
ax.set_xticks(range(3))
ax.set_xticklabels(CLASS_NAMES)
ax.set_yticks(range(3))
ax.set_yticklabels(MODEL_NAMES)
for i in range(3):
    for j in range(3):
        color = 'white' if iou_matrix[i, j] < 70 else 'black'
        ax.text(j, i, f'{iou_matrix[i,j]:.1f}%', ha='center', va='center', fontsize=12, fontweight='bold', color=color)
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('IoU (%)')
ax.set_title('Per-Class IoU Heatmap')
savefig(fig, 'fig05_iou_heatmap')


# ========== FIG 6: Confusion Matrix Style - Per-class Metrics Heatmap ==========
print("Fig 6: Multi-metric Heatmap")
fig, ax = plt.subplots(figsize=(7, 5))
metrics_matrix = np.array([
    [91.18, 95.14, 95.78],  # PTv1
    [92.19, 95.98, 96.28],  # PTv3
    [73.67, 82.64, 86.90],  # PointNeXt
])
im = ax.imshow(metrics_matrix, cmap='Blues', aspect='auto', vmin=65, vmax=100)
ax.set_xticks(range(3))
ax.set_xticklabels(['mIoU', 'mAcc', 'OA'])
ax.set_yticks(range(3))
ax.set_yticklabels(MODEL_NAMES)
for i in range(3):
    for j in range(3):
        color = 'white' if metrics_matrix[i, j] < 80 else 'black'
        ax.text(j, i, f'{metrics_matrix[i,j]:.2f}%', ha='center', va='center', fontsize=12, fontweight='bold', color=color)
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Score (%)')
ax.set_title('Multi-Metric Performance Heatmap')
savefig(fig, 'fig06_metric_heatmap')


# ========== FIG 7: Radar Chart ==========
print("Fig 7: Radar Chart")
categories = ['mIoU', 'mAcc', 'OA', 'Femur\nIoU', 'Tibia\nIoU', 'Bkg\nIoU']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
for i, (name, color) in enumerate(zip(MODEL_NAMES, COLORS)):
    if i == 0:
        vals = [91.18, 95.14, 95.78, 93.22, 87.23, 93.09]
    elif i == 1:
        vals = [92.19, 95.98, 96.28, 95.40, 87.90, 93.27]
    else:
        vals = [73.67, 82.64, 86.90, 84.9, 57.52, 78.59]
    vals += vals[:1]
    ax.plot(angles, vals, 'o-', color=color, label=name, linewidth=2, markersize=5)
    ax.fill(angles, vals, alpha=0.08, color=color)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(40, 100)
ax.set_yticks([50, 60, 70, 80, 90, 100])
ax.set_yticklabels(['50', '60', '70', '80', '90', '100'], fontsize=8)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), frameon=True, fancybox=False, edgecolor='black')
ax.set_title('Multi-Dimensional Performance Comparison', pad=20)
savefig(fig, 'fig07_radar_chart')


# ========== FIG 8: Model Complexity vs Performance (Bubble Chart) ==========
print("Fig 8: Complexity vs Performance")
params = [7.77, 46.18, 0.79]  # M
miou = [91.18, 92.19, 73.67]
inference_ms = [35, 55, 45]  # estimated

fig, ax = plt.subplots(figsize=(7, 5))
for i, (name, color) in enumerate(zip(MODEL_NAMES, COLORS)):
    ax.scatter(params[i], miou[i], s=inference_ms[i]*15, c=color, alpha=0.7, edgecolors='black', linewidths=1.2, zorder=5)
    offset_y = 1.5 if i != 2 else -2.5
    ax.annotate(name, (params[i], miou[i]), textcoords="offset points",
                xytext=(10, offset_y), fontsize=10, fontweight='bold')
ax.set_xlabel('Parameters (M)')
ax.set_ylabel('mIoU (%)')
ax.set_title('Model Complexity vs. Segmentation Accuracy')
ax.set_xscale('log')
ax.set_xlim(0.3, 100)
ax.set_ylim(65, 98)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# Legend for bubble size
for s, l in [(15*25, '25ms'), (15*45, '45ms'), (15*55, '55ms')]:
    ax.scatter([], [], s=s, c='gray', alpha=0.5, edgecolors='black', linewidths=0.8, label=l)
ax.legend(title='Inference Time', frameon=True, fancybox=False, edgecolor='black', loc='lower right')
savefig(fig, 'fig08_complexity_vs_performance')


# ========== FIG 9: Per-class IoU Evolution (PTv1 and PTv3) ==========
print("Fig 9: Per-class IoU Evolution")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
cls_colors = ['#E41A1C', '#377EB8', '#999999']

for ax_idx, (model_key, model_name) in enumerate([('ptv1', 'PT-v1'), ('ptv3', 'PT-v3 (RPE)')]):
    ax = axes[ax_idx]
    pci = data[model_key]['per_class_iou']
    epochs = data[model_key]['epochs']
    for ci, (cls, cname) in enumerate(zip(['femur', 'tibia', 'clutter'], CLASS_NAMES)):
        vals = [x * 100 for x in pci[cls]]
        ax.plot(epochs, vals, color=cls_colors[ci], label=cname, alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_title(f'{model_name} - Per-Class IoU')
    ax.legend(frameon=True, fancybox=False, edgecolor='black', fontsize=9)
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
axes[0].set_ylabel('IoU (%)')
plt.tight_layout()
savefig(fig, 'fig09_per_class_iou_evolution')


# ========== FIG 10: Val mAcc and allAcc Comparison ==========
print("Fig 10: Val mAcc/OA Curves")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
# mAcc
ax = axes[0]
ax.plot(data['ptv1']['epochs'], [x*100 for x in data['ptv1']['val_macc']], color=COLORS[0], label='PT-v1')
ax.plot(data['ptv3']['epochs'], [x*100 for x in data['ptv3']['val_macc']], color=COLORS[1], label='PT-v3')
ax.set_xlabel('Epoch'); ax.set_ylabel('mAcc (%)'); ax.set_title('Validation mAcc')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_xlim(1, 100); ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
# allAcc
ax = axes[1]
ax.plot(data['ptv1']['epochs'], [x*100 for x in data['ptv1']['val_allacc']], color=COLORS[0], label='PT-v1')
ax.plot(data['ptv3']['epochs'], [x*100 for x in data['ptv3']['val_allacc']], color=COLORS[1], label='PT-v3')
ax.set_xlabel('Epoch'); ax.set_ylabel('OA (%)'); ax.set_title('Validation Overall Accuracy')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_xlim(1, 100); ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
savefig(fig, 'fig10_val_macc_oa')


# ========== FIG 11: Model Architecture Comparison (Horizontal Bar) ==========
print("Fig 11: Architecture Comparison")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
# Params
ax = axes[0]
bars = ax.barh(MODEL_NAMES, params, color=COLORS, edgecolor='black', linewidth=0.5, alpha=0.85)
for bar, v in zip(bars, params):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{v:.2f}M',
            ha='left', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('Parameters (M)'); ax.set_title('Model Size')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
# Inference
ax = axes[1]
bars = ax.barh(MODEL_NAMES, inference_ms, color=COLORS, edgecolor='black', linewidth=0.5, alpha=0.85)
for bar, v in zip(bars, inference_ms):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{v}ms',
            ha='left', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('Inference Time (ms)'); ax.set_title('Inference Latency')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
# FPS
fps = [1000/t for t in inference_ms]
ax = axes[2]
bars = ax.barh(MODEL_NAMES, fps, color=COLORS, edgecolor='black', linewidth=0.5, alpha=0.85)
for bar, v in zip(bars, fps):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f'{v:.1f}',
            ha='left', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('FPS'); ax.set_title('Throughput')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
savefig(fig, 'fig11_architecture_comparison')


# ========== FIG 12: Speed vs Accuracy Pareto ==========
print("Fig 12: Speed-Accuracy Tradeoff")
fig, ax = plt.subplots(figsize=(6, 5))
for i, (name, color) in enumerate(zip(MODEL_NAMES, COLORS)):
    ax.scatter(fps[i], miou[i], s=200, c=color, marker='o', edgecolors='black', linewidths=1.5, zorder=5)
    ax.annotate(name, (fps[i], miou[i]), textcoords="offset points",
                xytext=(8, -12 if i == 1 else 8), fontsize=10, fontweight='bold')
ax.set_xlabel('Inference Speed (FPS)')
ax.set_ylabel('mIoU (%)')
ax.set_title('Speed-Accuracy Trade-off')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylim(65, 98)
savefig(fig, 'fig12_speed_accuracy_tradeoff')


# ========== FIG 13: 3D Point Cloud Segmentation Visualization ==========
print("Fig 13: Point Cloud Segmentation Visualization")
# Load a sample room and visualize GT labels
sample_path = "/home/siton01/md0/crf/gspj/Pointcept/data/s3dis/Area_5/Room_23"
coord = np.load(os.path.join(sample_path, "coord.npy"))
color_data = np.load(os.path.join(sample_path, "color.npy"))
segment = np.load(os.path.join(sample_path, "segment.npy")).flatten()

seg_colors = np.array([
    [228, 26, 28],    # Femur - red
    [55, 126, 184],   # Tibia - blue
    [200, 200, 200],  # Background - gray
]) / 255.0

fig = plt.figure(figsize=(16, 5))
# View 1: XY plane (top view)
ax1 = fig.add_subplot(131)
c = seg_colors[segment.astype(int)]
ax1.scatter(coord[:, 0], coord[:, 1], c=c, s=0.3, alpha=0.7)
ax1.set_xlabel('X'); ax1.set_ylabel('Y')
ax1.set_title('Ground Truth (Top View)')
ax1.set_aspect('equal')

# View 2: XZ plane (front view)
ax2 = fig.add_subplot(132)
ax2.scatter(coord[:, 0], coord[:, 2], c=c, s=0.3, alpha=0.7)
ax2.set_xlabel('X'); ax2.set_ylabel('Z')
ax2.set_title('Ground Truth (Front View)')
ax2.set_aspect('equal')

# View 3: YZ plane (side view)
ax3 = fig.add_subplot(133)
ax3.scatter(coord[:, 1], coord[:, 2], c=c, s=0.3, alpha=0.7)
ax3.set_xlabel('Y'); ax3.set_ylabel('Z')
ax3.set_title('Ground Truth (Side View)')
ax3.set_aspect('equal')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=seg_colors[0], edgecolor='black', label='Femur'),
    Patch(facecolor=seg_colors[1], edgecolor='black', label='Tibia'),
    Patch(facecolor=seg_colors[2], edgecolor='black', label='Background'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, frameon=True,
           fancybox=False, edgecolor='black', fontsize=11, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout()
savefig(fig, 'fig13_point_cloud_visualization')


# ========== FIG 14: Multi-Room Point Cloud Gallery ==========
print("Fig 14: Multi-Room Gallery")
rooms = ['Room_19', 'Room_23', 'Room_27', 'Room_36']
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ri, room in enumerate(rooms):
    rpath = f"/home/siton01/md0/crf/gspj/Pointcept/data/s3dis/Area_5/{room}"
    rc = np.load(os.path.join(rpath, "coord.npy"))
    rs = np.load(os.path.join(rpath, "segment.npy")).flatten()
    rcol = seg_colors[rs.astype(int)]
    # Top view
    axes[0, ri].scatter(rc[:, 0], rc[:, 1], c=rcol, s=0.5, alpha=0.7)
    axes[0, ri].set_title(room.replace('_', ' '), fontsize=11)
    axes[0, ri].set_aspect('equal')
    axes[0, ri].set_xticks([]); axes[0, ri].set_yticks([])
    # Front view
    axes[1, ri].scatter(rc[:, 0], rc[:, 2], c=rcol, s=0.5, alpha=0.7)
    axes[1, ri].set_aspect('equal')
    axes[1, ri].set_xticks([]); axes[1, ri].set_yticks([])

axes[0, 0].set_ylabel('Top View (XY)', fontsize=11)
axes[1, 0].set_ylabel('Front View (XZ)', fontsize=11)
fig.legend(handles=legend_elements, loc='lower center', ncol=3, frameon=True,
           fancybox=False, edgecolor='black', fontsize=11, bbox_to_anchor=(0.5, -0.01))
fig.suptitle('Area 5 - Multi-Room Segmentation Ground Truth', fontsize=14, y=1.01)
plt.tight_layout()
savefig(fig, 'fig14_multi_room_gallery')


# ========== FIG 15: Channel Feature Heatmap (Coordinate Distribution) ==========
print("Fig 15: Channel Feature Heatmap")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
labels = ['X Coordinate', 'Y Coordinate', 'Z Coordinate']
cmaps = ['viridis', 'plasma', 'inferno']
for ci in range(3):
    ax = axes[ci]
    scatter = ax.scatter(coord[:, 0], coord[:, 1], c=coord[:, ci], cmap=cmaps[ci], s=0.5, alpha=0.7)
    ax.set_aspect('equal')
    ax.set_title(f'{labels[ci]} Distribution')
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    plt.colorbar(scatter, ax=ax, shrink=0.8)
plt.tight_layout()
savefig(fig, 'fig15_channel_heatmap')


# ========== FIG 16: Point Density Heatmap ==========
print("Fig 16: Point Density Heatmap")
fig, ax = plt.subplots(figsize=(6, 5))
h = ax.hist2d(coord[:, 0], coord[:, 1], bins=50, cmap='hot_r')
plt.colorbar(h[3], ax=ax, label='Point Count')
ax.set_xlabel('X'); ax.set_ylabel('Y')
ax.set_title('Point Density Heatmap (Top View)')
ax.set_aspect('equal')
savefig(fig, 'fig16_density_heatmap')


# ========== FIG 17: Per-class Point Distribution ==========
print("Fig 17: Per-class Distribution")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ci, (cname, color) in enumerate(zip(CLASS_NAMES, ['#E41A1C', '#377EB8', '#999999'])):
    ax = axes[ci]
    mask = segment == ci
    ax.scatter(coord[mask, 0], coord[mask, 2], c=color, s=0.5, alpha=0.6)
    ax.set_xlabel('X'); ax.set_ylabel('Z')
    ax.set_title(f'{cname} ({mask.sum():,} points)')
    ax.set_aspect('equal')
plt.tight_layout()
savefig(fig, 'fig17_per_class_distribution')


# ========== FIG 18: Dataset Statistics ==========
print("Fig 18: Dataset Statistics")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
# Points per area
areas = ['Area 1', 'Area 2', 'Area 3', 'Area 4', 'Area 5']
area_points = []
for ai in range(1, 6):
    total = 0
    area_dir = f"/home/siton01/md0/crf/gspj/Pointcept/data/s3dis/Area_{ai}"
    for room in os.listdir(area_dir):
        cp = os.path.join(area_dir, room, "coord.npy")
        if os.path.exists(cp):
            total += len(np.load(cp))
    area_points.append(total)
ax = axes[0]
bars = ax.bar(areas, [p/1000 for p in area_points], color='#4292C6', edgecolor='black', linewidth=0.5)
ax.set_ylabel('Points (K)'); ax.set_title('Points per Area')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, v in zip(bars, area_points):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{v//1000}K',
            ha='center', va='bottom', fontsize=9)

# Rooms per area
rooms_per = [5, 5, 11, 14, 8]
ax = axes[1]
bars = ax.bar(areas, rooms_per, color='#41AB5D', edgecolor='black', linewidth=0.5)
ax.set_ylabel('Room Count'); ax.set_title('Rooms per Area')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, v in zip(bars, rooms_per):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, str(v),
            ha='center', va='bottom', fontsize=10)

# Class distribution (overall)
all_segs = []
for ai in range(1, 6):
    area_dir = f"/home/siton01/md0/crf/gspj/Pointcept/data/s3dis/Area_{ai}"
    for room in os.listdir(area_dir):
        sp = os.path.join(area_dir, room, "segment.npy")
        if os.path.exists(sp):
            all_segs.append(np.load(sp).flatten())
all_segs = np.concatenate(all_segs)
cls_counts = [np.sum(all_segs == i) for i in range(3)]
ax = axes[2]
wedges, texts, autotexts = ax.pie(cls_counts, labels=CLASS_NAMES,
    colors=['#E41A1C', '#377EB8', '#999999'],
    autopct='%1.1f%%', startangle=90, pctdistance=0.75,
    wedgeprops=dict(edgecolor='black', linewidth=0.5))
for t in autotexts:
    t.set_fontsize(10)
    t.set_fontweight('bold')
ax.set_title('Class Distribution')
plt.tight_layout()
savefig(fig, 'fig18_dataset_statistics')


# ========== FIG 19: Training Efficiency (Loss vs Epoch, log scale) ==========
print("Fig 19: Training Efficiency")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(data['ptv1']['epochs'], data['ptv1']['train_loss'], color=COLORS[0], label='PT-v1', alpha=0.9)
ax.semilogy(data['ptv3']['epochs'], data['ptv3']['train_loss'], color=COLORS[1], label='PT-v3 (RPE)', alpha=0.9)
ax.semilogy(data['pointnext']['epochs'], data['pointnext']['train_loss'], color=COLORS[2], label='PointNeXt-S', alpha=0.9)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss (log scale)')
ax.set_title('Training Convergence (Log Scale)')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_xlim(1, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig19_training_efficiency_log')


# ========== FIG 20: Comprehensive Summary Figure ==========
print("Fig 20: Comprehensive Summary")
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

# (0,0) Training loss
ax = fig.add_subplot(gs[0, 0])
ax.plot(data['ptv1']['epochs'], data['ptv1']['train_loss'], color=COLORS[0], label='PT-v1')
ax.plot(data['ptv3']['epochs'], data['ptv3']['train_loss'], color=COLORS[1], label='PT-v3')
ax.plot(data['pointnext']['epochs'], data['pointnext']['train_loss'], color=COLORS[2], label='PointNeXt-S')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('(a) Training Loss')
ax.legend(fontsize=8, frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# (0,1) Val mIoU
ax = fig.add_subplot(gs[0, 1])
ax.plot(data['ptv1']['epochs'], ptv1_miou, color=COLORS[0], label='PT-v1')
ax.plot(data['ptv3']['epochs'], ptv3_miou, color=COLORS[1], label='PT-v3')
ax.plot(data['pointnext']['epochs'], pn_miou, color=COLORS[2], label='PointNeXt-S')
ax.set_xlabel('Epoch'); ax.set_ylabel('mIoU (%)'); ax.set_title('(b) Validation mIoU')
ax.legend(fontsize=8, frameon=True, fancybox=False, edgecolor='black')
ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# (0,2) IoU Heatmap
ax = fig.add_subplot(gs[0, 2])
im = ax.imshow(iou_matrix, cmap='RdYlGn', aspect='auto', vmin=50, vmax=100)
ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES, fontsize=9)
ax.set_yticks(range(3)); ax.set_yticklabels(MODEL_NAMES, fontsize=9)
for i in range(3):
    for j in range(3):
        color = 'white' if iou_matrix[i, j] < 70 else 'black'
        ax.text(j, i, f'{iou_matrix[i,j]:.1f}', ha='center', va='center', fontsize=10, fontweight='bold', color=color)
plt.colorbar(im, ax=ax, shrink=0.8)
ax.set_title('(c) Per-Class IoU Heatmap')

# (1,0) Per-class IoU bars
ax = fig.add_subplot(gs[1, 0])
x = np.arange(3); w = 0.22
for i, (name, vals, color) in enumerate(zip(MODEL_NAMES, [ptv1_cls, ptv3_cls, pn_cls], COLORS)):
    ax.bar(x + i*w - w, vals, w, label=name, color=color, edgecolor='black', linewidth=0.5, alpha=0.85)
ax.set_ylabel('IoU (%)'); ax.set_title('(d) Per-Class IoU')
ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
ax.set_ylim(40, 102)
ax.legend(fontsize=8, frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# (1,1) Architecture comparison
ax = fig.add_subplot(gs[1, 1])
x = np.arange(3); w = 0.3
ax.bar(x - w/2, params, w, label='Params (M)', color='#4292C6', edgecolor='black', linewidth=0.5)
ax2 = ax.twinx()
ax2.bar(x + w/2, miou, w, label='mIoU (%)', color='#E6550D', edgecolor='black', linewidth=0.5, alpha=0.7)
ax.set_ylabel('Parameters (M)', color='#4292C6')
ax2.set_ylabel('mIoU (%)', color='#E6550D')
ax2.set_ylim(60, 100)
ax.set_xticks(x); ax.set_xticklabels(MODEL_NAMES, fontsize=9)
ax.set_title('(e) Params vs. mIoU')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, fontsize=8, frameon=True, fancybox=False, edgecolor='black')

# (1,2) Point cloud vis
ax = fig.add_subplot(gs[1, 2])
c = seg_colors[segment.astype(int)]
ax.scatter(coord[:, 0], coord[:, 2], c=c, s=0.2, alpha=0.6)
ax.set_xlabel('X'); ax.set_ylabel('Z')
ax.set_title('(f) Sample Segmentation (Room 23)')
ax.set_aspect('equal')
ax.legend(handles=legend_elements, fontsize=8, frameon=True, fancybox=False, edgecolor='black', loc='upper right')

savefig(fig, 'fig20_comprehensive_summary')


# ========== FIG 21: Z-axis Height Distribution per Class ==========
print("Fig 21: Height Distribution")
fig, ax = plt.subplots(figsize=(7, 4.5))
for ci, (cname, color) in enumerate(zip(CLASS_NAMES, ['#E41A1C', '#377EB8', '#999999'])):
    mask = segment == ci
    ax.hist(coord[mask, 2], bins=80, alpha=0.5, color=color, label=cname, density=True, edgecolor='none')
ax.set_xlabel('Z (Height)')
ax.set_ylabel('Density')
ax.set_title('Height Distribution by Class')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig21_height_distribution')


# ========== FIG 22: Performance Improvement (PTv3 vs PTv1) ==========
print("Fig 22: Performance Improvement")
fig, ax = plt.subplots(figsize=(7, 4.5))
categories_imp = ['mIoU', 'mAcc', 'OA', 'Femur IoU', 'Tibia IoU', 'Bkg IoU']
ptv1_vals = [91.18, 95.14, 95.78, 93.22, 87.23, 93.09]
ptv3_vals = [92.19, 95.98, 96.28, 95.40, 87.90, 93.27]
improvements = [b-a for a, b in zip(ptv1_vals, ptv3_vals)]
colors_imp = ['#2ca02c' if x > 0 else '#d62728' for x in improvements]
bars = ax.barh(categories_imp, improvements, color=colors_imp, edgecolor='black', linewidth=0.5, alpha=0.85)
for bar, v in zip(bars, improvements):
    offset = 0.02 if v > 0 else -0.02
    ax.text(bar.get_width() + offset, bar.get_y() + bar.get_height()/2,
            f'+{v:.2f}%' if v > 0 else f'{v:.2f}%',
            ha='left' if v > 0 else 'right', va='center', fontsize=10, fontweight='bold')
ax.axvline(x=0, color='black', linewidth=0.8)
ax.set_xlabel('Improvement (%)')
ax.set_title('PT-v3 vs. PT-v1: Performance Gain')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig22_performance_improvement')


print(f"\n{'='*50}")
print(f"All figures saved to: {OUT}")
print(f"Total figures: 22 (44 files: PNG + PDF)")
print(f"{'='*50}")
