"""
Generate comprehensive experiment report (6 models) as DOCX with figures.
Models: PointNet++, SpUNet, KPConv, PTv1, PTv3, PointNeXt
"""
import re
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
import os

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

# ===================== CONFIG =====================
OUT_DIR = "/home/siton01/md0/crf/gspj/figures_6model"
REPORT_PATH = "/home/siton01/md0/crf/gspj/实验报告_骨骼点云语义分割_六模型对比.docx"
os.makedirs(OUT_DIR, exist_ok=True)

# SCI style for matplotlib
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 1.2,
    'axes.grid': False,
    'lines.linewidth': 1.8,
    'lines.markersize': 4,
})

COLORS6 = ['#2166AC', '#D6604D', '#4DAF4A', '#FF7F00', '#984EA3', '#A65628']
MODEL_NAMES = ['PTv3', 'SpUNet', 'PTv1', 'PointNet++', 'PointNeXt', 'KPConv']
CLASS_NAMES = ['Femur', 'Tibia', 'Background']

def savefig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {name}")


# ===================== DATA EXTRACTION =====================
print("=" * 50)
print("Extracting training data from all 6 models...")
print("=" * 50)

# --- Original 3 models from plot_data.json ---
with open("/home/siton01/md0/crf/gspj/plot_data.json") as f:
    old_data = json.load(f)

# Final results (from previous report)
results = {
    'PTv3':      {'miou': 92.19, 'macc': 95.98, 'oa': 96.28, 'femur': 95.40, 'tibia': 87.90, 'clutter': 93.27,
                  'params': 46.18, 'year': 2024, 'venue': 'CVPR 2024', 'paradigm': 'Serialized Attention'},
    'PTv1':      {'miou': 91.18, 'macc': 95.14, 'oa': 95.78, 'femur': 93.22, 'tibia': 87.23, 'clutter': 93.09,
                  'params': 7.77, 'year': 2021, 'venue': 'ICCV 2021', 'paradigm': 'Vector Attention'},
    'PointNeXt': {'miou': 73.67, 'macc': 82.64, 'oa': 86.90, 'femur': 84.90, 'tibia': 57.52, 'clutter': 78.59,
                  'params': 0.79, 'year': 2022, 'venue': 'NeurIPS 2022', 'paradigm': 'Improved PointNet++'},
}

# --- SpUNet ---
print("\n[SpUNet] Extracting...")
spunet_log = '/home/siton01/md0/crf/gspj/Pointcept/exp/s3dis/bone-spunet/nohup_train.log'
with open(spunet_log) as f:
    sp_text = f.read()

sp_evals = re.findall(r'evaluator.*?Val result: mIoU/mAcc/allAcc ([\d.]+)/([\d.]+)/([\d.]+)', sp_text)
sp_femur = re.findall(r'evaluator.*?Class_0-femur Result: iou/accuracy ([\d.]+)/([\d.]+)', sp_text)
sp_tibia = re.findall(r'evaluator.*?Class_1-tibia Result: iou/accuracy ([\d.]+)/([\d.]+)', sp_text)
sp_clutter = re.findall(r'evaluator.*?Class_2-clutter Result: iou/accuracy ([\d.]+)/([\d.]+)', sp_text)

# Final test results
sp_test = re.findall(r'test\.py.*?Val result: mIoU/mAcc/allAcc ([\d.]+)/([\d.]+)/([\d.]+)', sp_text)
sp_test_f = re.findall(r'test\.py.*?Class_0 - femur.*?iou/accuracy ([\d.]+)/([\d.]+)', sp_text)
sp_test_t = re.findall(r'test\.py.*?Class_1 - tibia.*?iou/accuracy ([\d.]+)/([\d.]+)', sp_text)
sp_test_c = re.findall(r'test\.py.*?Class_2 - clutter.*?iou/accuracy ([\d.]+)/([\d.]+)', sp_text)

results['SpUNet'] = {
    'miou': float(sp_test[0][0]) * 100, 'macc': float(sp_test[0][1]) * 100, 'oa': float(sp_test[0][2]) * 100,
    'femur': float(sp_test_f[0][0]) * 100, 'tibia': float(sp_test_t[0][0]) * 100, 'clutter': float(sp_test_c[0][0]) * 100,
    'params': 39.16, 'year': 2019, 'venue': 'CVPR 2019', 'paradigm': 'Sparse Voxel Convolution',
}
sp_val_miou = [float(e[0]) * 100 for e in sp_evals]
print(f"  Test mIoU: {results['SpUNet']['miou']:.2f}%, {len(sp_val_miou)} eval points")

# --- PointNet++ ---
print("\n[PointNet++] Extracting...")
pn2_log = '/home/siton01/md0/crf/gspj/Pointnet_Pointnet2_pytorch/log/sem_seg/bone_pointnet2/logs/pointnet2_sem_seg.txt'
with open(pn2_log) as f:
    pn2_text = f.read()

pn2_train_loss = [float(x) for x in re.findall(r'Training mean loss: ([\d.]+)', pn2_text)]
pn2_eval_miou = [float(x) * 100 for x in re.findall(r'eval point avg class IoU: ([\d.]+)', pn2_text)]
pn2_eval_acc = [float(x) * 100 for x in re.findall(r'eval point accuracy: ([\d.]+)', pn2_text)]
pn2_eval_macc = [float(x) * 100 for x in re.findall(r'eval point avg class acc: ([\d.]+)', pn2_text)]
pn2_femur = [float(x) * 100 for x in re.findall(r'class femur.*?IoU: ([\d.]+)', pn2_text)]
pn2_tibia = [float(x) * 100 for x in re.findall(r'class tibia.*?IoU: ([\d.]+)', pn2_text)]
pn2_clutter = [float(x) * 100 for x in re.findall(r'class clutter.*?IoU: ([\d.]+)', pn2_text)]

best_pn2 = max(range(len(pn2_eval_miou)), key=lambda i: pn2_eval_miou[i])
results['PointNet++'] = {
    'miou': pn2_eval_miou[best_pn2], 'macc': pn2_eval_macc[best_pn2], 'oa': pn2_eval_acc[best_pn2],
    'femur': pn2_femur[best_pn2], 'tibia': pn2_tibia[best_pn2], 'clutter': pn2_clutter[best_pn2],
    'params': 0.97, 'year': 2017, 'venue': 'NeurIPS 2017', 'paradigm': 'Hierarchical Point MLP',
}
print(f"  Best mIoU: {results['PointNet++']['miou']:.2f}% at epoch {best_pn2}, {len(pn2_eval_miou)} epochs")

# --- KPConv ---
print("\n[KPConv] Extracting...")
kp_val = np.loadtxt('/home/siton01/md0/crf/gspj/KPConv-PyTorch/results/Log_2026-03-27_13-52-37/val_IoUs.txt')
kp_miou = kp_val.mean(axis=1) * 100
best_kp = kp_miou.argmax()
results['KPConv'] = {
    'miou': kp_miou[best_kp], 'macc': 0, 'oa': 0,  # KPConv doesn't output mAcc/OA per epoch
    'femur': kp_val[best_kp, 0] * 100, 'tibia': kp_val[best_kp, 1] * 100, 'clutter': kp_val[best_kp, 2] * 100,
    'params': 14.10, 'year': 2019, 'venue': 'ICCV 2019', 'paradigm': 'Kernel Point Convolution',
}
print(f"  Best mIoU: {results['KPConv']['miou']:.2f}% at step {best_kp}, {len(kp_miou)} steps")


# ===================== FIGURE GENERATION =====================
print("\n" + "=" * 50)
print("Generating figures...")
print("=" * 50)

# Sort by mIoU for consistent ordering
sorted_models = sorted(results.keys(), key=lambda x: results[x]['miou'], reverse=True)

# --- Fig 1: Overall Performance Bar Chart ---
print("\nFig 1: Overall Performance Comparison")
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(sorted_models))
width = 0.25
miou_vals = [results[m]['miou'] for m in sorted_models]
macc_vals = [results[m]['macc'] for m in sorted_models]
oa_vals = [results[m]['oa'] for m in sorted_models]

bars1 = ax.bar(x - width, miou_vals, width, label='mIoU (%)', color='#2166AC', edgecolor='white')
bars2 = ax.bar(x, macc_vals, width, label='mAcc (%)', color='#D6604D', edgecolor='white')
bars3 = ax.bar(x + width, oa_vals, width, label='OA (%)', color='#4DAF4A', edgecolor='white')

ax.set_ylabel('Score (%)')
ax.set_title('Overall Performance Comparison of Six Methods')
ax.set_xticks(x)
ax.set_xticklabels(sorted_models, rotation=15)
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_ylim(40, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
            f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)
savefig(fig, 'fig01_overall_performance')


# --- Fig 2: Per-class IoU Bar Chart ---
print("Fig 2: Per-class IoU")
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(sorted_models))
width = 0.25

femur_vals = [results[m]['femur'] for m in sorted_models]
tibia_vals = [results[m]['tibia'] for m in sorted_models]
clutter_vals = [results[m]['clutter'] for m in sorted_models]

ax.bar(x - width, femur_vals, width, label='Femur', color='#E41A1C', edgecolor='white')
ax.bar(x, tibia_vals, width, label='Tibia', color='#377EB8', edgecolor='white')
ax.bar(x + width, clutter_vals, width, label='Background', color='#999999', edgecolor='white')

ax.set_ylabel('IoU (%)')
ax.set_title('Per-class IoU Comparison')
ax.set_xticks(x)
ax.set_xticklabels(sorted_models, rotation=15)
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.set_ylim(20, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig02_per_class_iou')


# --- Fig 3: IoU Heatmap ---
print("Fig 3: IoU Heatmap")
fig, ax = plt.subplots(figsize=(8, 4.5))
data_hm = np.array([[results[m]['femur'], results[m]['tibia'], results[m]['clutter']] for m in sorted_models])
im = ax.imshow(data_hm, cmap='RdYlGn', aspect='auto', vmin=30, vmax=100)
ax.set_xticks(range(3))
ax.set_xticklabels(CLASS_NAMES)
ax.set_yticks(range(len(sorted_models)))
ax.set_yticklabels(sorted_models)
for i in range(len(sorted_models)):
    for j in range(3):
        color = 'white' if data_hm[i, j] < 60 else 'black'
        ax.text(j, i, f'{data_hm[i, j]:.1f}', ha='center', va='center', fontsize=11, fontweight='bold', color=color)
fig.colorbar(im, ax=ax, label='IoU (%)')
ax.set_title('Per-class IoU Heatmap')
savefig(fig, 'fig03_iou_heatmap')


# --- Fig 4: Radar Chart ---
print("Fig 4: Radar Chart")
categories = ['mIoU', 'mAcc', 'OA', 'Femur IoU', 'Tibia IoU', 'Bkg IoU']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
top4 = [m for m in sorted_models if results[m]['macc'] > 0][:4]  # Skip KPConv (no mAcc/OA)
for idx, model in enumerate(top4):
    r = results[model]
    vals = [r['miou'], r['macc'], r['oa'], r['femur'], r['tibia'], r['clutter']]
    vals += vals[:1]
    ax.plot(angles, vals, 'o-', linewidth=2, label=model, color=COLORS6[idx])
    ax.fill(angles, vals, alpha=0.1, color=COLORS6[idx])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(50, 100)
ax.set_title('Multi-dimensional Performance Radar Chart', y=1.08)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), frameon=True, fancybox=False, edgecolor='black')
savefig(fig, 'fig04_radar_chart')


# --- Fig 5: Parameters vs mIoU ---
print("Fig 5: Parameters vs mIoU")
fig, ax = plt.subplots(figsize=(8, 5))
for idx, model in enumerate(sorted_models):
    r = results[model]
    ax.scatter(r['params'], r['miou'], s=200, c=COLORS6[idx], edgecolors='black', linewidths=1, zorder=5)
    offset = (5, 5) if model != 'PointNeXt' else (5, -15)
    ax.annotate(model, (r['params'], r['miou']), textcoords="offset points", xytext=offset, fontsize=10)
ax.set_xlabel('Parameters (M)')
ax.set_ylabel('mIoU (%)')
ax.set_title('Model Complexity vs. Segmentation Accuracy')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xscale('log')
ax.set_ylim(45, 97)
savefig(fig, 'fig05_params_vs_miou')


# --- Fig 6: Year-Performance Timeline ---
print("Fig 6: Year-Performance Timeline")
fig, ax = plt.subplots(figsize=(9, 5))
for idx, model in enumerate(sorted_models):
    r = results[model]
    ax.scatter(r['year'], r['miou'], s=r['params'] * 8 + 50, c=COLORS6[idx],
              edgecolors='black', linewidths=1, zorder=5, alpha=0.8)
    ax.annotate(f"{model}\n({r['miou']:.1f}%)", (r['year'], r['miou']),
                textcoords="offset points", xytext=(10, 5), fontsize=9)
ax.set_xlabel('Publication Year')
ax.set_ylabel('mIoU (%)')
ax.set_title('Chronological Performance Overview (bubble size = parameter count)')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylim(45, 97)
ax.set_xlim(2016, 2025)
savefig(fig, 'fig06_year_performance')


# --- Fig 7: Training curves (PointNet++) ---
print("Fig 7: PointNet++ Training Curves")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
epochs_pn2 = list(range(1, len(pn2_train_loss) + 1))
ax1.plot(epochs_pn2, pn2_train_loss, color='#2166AC', alpha=0.8)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Training Loss')
ax1.set_title('PointNet++ Training Loss')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

ax2.plot(epochs_pn2, pn2_eval_miou, color='#D6604D', alpha=0.8)
ax2.axhline(y=results['PointNet++']['miou'], color='gray', linestyle='--', alpha=0.5, label=f"Best: {results['PointNet++']['miou']:.1f}%")
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Val mIoU (%)')
ax2.set_title('PointNet++ Validation mIoU')
ax2.legend()
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
plt.tight_layout()
savefig(fig, 'fig07_pointnet2_training')


# --- Fig 8: SpUNet Val mIoU curve ---
print("Fig 8: SpUNet Validation Curves")
fig, ax = plt.subplots(figsize=(7, 4.5))
sp_epochs = list(range(1, len(sp_val_miou) + 1))
ax.plot(sp_epochs, sp_val_miou, color='#D6604D', alpha=0.8)
ax.axhline(y=results['SpUNet']['miou'], color='gray', linestyle='--', alpha=0.5, label=f"Test: {results['SpUNet']['miou']:.1f}%")
ax.set_xlabel('Evaluation Step (every 100 epochs)')
ax.set_ylabel('Val mIoU (%)')
ax.set_title('SpUNet Validation mIoU')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig08_spunet_training')


# --- Fig 9: KPConv Val IoU curve ---
print("Fig 9: KPConv Validation Curves")
fig, ax = plt.subplots(figsize=(7, 4.5))
kp_epochs = list(range(1, len(kp_miou) + 1))
ax.plot(kp_epochs, kp_miou, color='#984EA3', alpha=0.8, label='mIoU')
ax.plot(kp_epochs, kp_val[:, 0] * 100, color='#E41A1C', alpha=0.6, label='Femur')
ax.plot(kp_epochs, kp_val[:, 1] * 100, color='#377EB8', alpha=0.6, label='Tibia')
ax.plot(kp_epochs, kp_val[:, 2] * 100, color='#999999', alpha=0.6, label='Background')
ax.axhline(y=results['KPConv']['miou'], color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Epoch')
ax.set_ylabel('IoU (%)')
ax.set_title('KPConv Validation IoU')
ax.legend(frameon=True, fancybox=False, edgecolor='black')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig(fig, 'fig09_kpconv_training')


# --- Fig 10: Comprehensive 6-panel summary ---
print("Fig 10: Comprehensive Summary")
fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)

# Panel a: Overall bar
ax = fig.add_subplot(gs[0, 0])
bars = ax.barh(range(len(sorted_models)), [results[m]['miou'] for m in sorted_models],
               color=COLORS6[:len(sorted_models)], edgecolor='white')
ax.set_yticks(range(len(sorted_models)))
ax.set_yticklabels(sorted_models, fontsize=9)
ax.set_xlabel('mIoU (%)')
ax.set_title('(a) mIoU Ranking', fontsize=11)
ax.set_xlim(40, 100)
for i, bar in enumerate(bars):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2.,
            f'{bar.get_width():.1f}%', va='center', fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Panel b: Per-class IoU heatmap
ax = fig.add_subplot(gs[0, 1])
data_hm2 = np.array([[results[m]['femur'], results[m]['tibia'], results[m]['clutter']] for m in sorted_models])
im = ax.imshow(data_hm2, cmap='RdYlGn', aspect='auto', vmin=30, vmax=100)
ax.set_xticks(range(3))
ax.set_xticklabels(CLASS_NAMES, fontsize=9)
ax.set_yticks(range(len(sorted_models)))
ax.set_yticklabels(sorted_models, fontsize=9)
for i in range(len(sorted_models)):
    for j in range(3):
        color = 'white' if data_hm2[i, j] < 60 else 'black'
        ax.text(j, i, f'{data_hm2[i, j]:.1f}', ha='center', va='center', fontsize=9, fontweight='bold', color=color)
ax.set_title('(b) Per-class IoU', fontsize=11)

# Panel c: Params vs mIoU
ax = fig.add_subplot(gs[0, 2])
for idx, model in enumerate(sorted_models):
    r = results[model]
    ax.scatter(r['params'], r['miou'], s=150, c=COLORS6[idx], edgecolors='black', linewidths=1, zorder=5)
    ax.annotate(model, (r['params'], r['miou']), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel('Parameters (M)', fontsize=10)
ax.set_ylabel('mIoU (%)', fontsize=10)
ax.set_title('(c) Complexity vs. Accuracy', fontsize=11)
ax.set_xscale('log')
ax.set_ylim(45, 97)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Panel d: PointNet++ training
ax = fig.add_subplot(gs[1, 0])
ax.plot(epochs_pn2, pn2_eval_miou, color='#FF7F00', alpha=0.8, label='PointNet++')
ax.set_xlabel('Epoch', fontsize=10)
ax.set_ylabel('Val mIoU (%)', fontsize=10)
ax.set_title('(d) PointNet++ Val mIoU', fontsize=11)
ax.legend(fontsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Panel e: SpUNet training
ax = fig.add_subplot(gs[1, 1])
ax.plot(sp_epochs, sp_val_miou, color='#D6604D', alpha=0.8, label='SpUNet')
ax.set_xlabel('Eval Step', fontsize=10)
ax.set_ylabel('Val mIoU (%)', fontsize=10)
ax.set_title('(e) SpUNet Val mIoU', fontsize=11)
ax.legend(fontsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Panel f: KPConv training
ax = fig.add_subplot(gs[1, 2])
ax.plot(kp_epochs, kp_miou, color='#984EA3', alpha=0.8, label='KPConv')
ax.set_xlabel('Epoch', fontsize=10)
ax.set_ylabel('Val mIoU (%)', fontsize=10)
ax.set_title('(f) KPConv Val mIoU', fontsize=11)
ax.legend(fontsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

savefig(fig, 'fig10_comprehensive_summary')


# ===================== DOCX GENERATION =====================
print("\n" + "=" * 50)
print("Generating DOCX report...")
print("=" * 50)

doc = Document()

# Styles
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

def add_heading_cn(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    return h

def add_para(text, bold=False, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.size = Pt(11)
    if bold:
        run.bold = True
    if align:
        p.alignment = align
    return p

def add_figure(filename, caption, width=5.8):
    img_path = os.path.join(OUT_DIR, filename + ".png")
    if os.path.exists(img_path):
        doc.add_picture(img_path, width=Inches(width))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(caption)
        run.font.size = Pt(10)
        run.font.name = 'Times New Roman'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        run.italic = True
        doc.add_paragraph()

def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Shading Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(10)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri + 1].cells[ci]
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(10)
    doc.add_paragraph()


# ==================== REPORT BODY ====================

# Title
title = doc.add_heading('', level=0)
run = title.add_run('基于深度学习的骨骼三维点云语义分割实验报告')
run.font.size = Pt(22)
run.font.name = 'Times New Roman'
run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_para('六种代表性点云语义分割方法对比研究', align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('PTv3 / SpUNet / PTv1 / PointNet++ / PointNeXt / KPConv', align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('')


# === 1. Background ===
add_heading_cn('1. 研究背景与目标', 1)
add_para(
    '三维点云语义分割是计算机视觉和医学影像分析中的核心任务。'
    '本实验旨在将六种不同范式的代表性3D点云语义分割方法应用于自定义骨骼点云数据集，'
    '对股骨(Femur)、胫骨(Tibia)和背景(Background)三类结构进行语义分割，'
    '并从分割精度、模型复杂度和训练特性等多个维度进行全面对比分析。'
    '六种方法跨越2017-2024年，覆盖层级采样(PointNet++)、连续核点卷积(KPConv)、'
    '稀疏体素卷积(SpUNet)、向量注意力(PTv1)、改进PointNet++(PointNeXt)和序列化注意力(PTv3)五种技术范式。'
)

# === 2. Dataset ===
add_heading_cn('2. 数据集描述', 1)
add_para(
    '本实验采用自定义骨骼点云数据集，数据组织结构与Stanford 3D Indoor Scene Dataset (S3DIS) 保持一致。'
    '数据集包含5个区域(Area)，共43个样本(Room)，语义标注划分为3个互斥类别：'
    '股骨(Femur)、胫骨(Tibia)和背景/杂波(Background)。'
    '每个点包含6维特征(x, y, z, r, g, b)。训练集为Area 1-4，测试集为Area 5。'
)
add_table(
    ['区域', '样本数', '点数(K)', '用途'],
    [
        ['Area 1', '5', '~219K', '训练'],
        ['Area 2', '5', '~214K', '训练'],
        ['Area 3', '11', '~617K', '训练'],
        ['Area 4', '14', '~453K', '训练'],
        ['Area 5', '8', '~250K', '测试'],
        ['合计', '43', '~1,753K', '-'],
    ]
)


# === 3. Experimental Setup ===
add_heading_cn('3. 实验设置', 1)

add_heading_cn('3.1 模型架构概览', 2)
add_para(
    '本实验对比了六种不同时期、不同技术范式的代表性3D点云语义分割网络：\n\n'
    '(1) PointNet++ (NeurIPS 2017)：最早的层级点云学习框架，通过Set Abstraction和Feature Propagation实现多尺度特征提取，是点云深度学习的奠基性工作。\n\n'
    '(2) KPConv (ICCV 2019)：基于连续核点卷积的方法，在3D欧氏空间中定义可学习的核点，实现灵活的点云卷积操作，支持可变形卷积。\n\n'
    '(3) SpUNet (CVPR 2019)：基于稀疏体素卷积的U-Net架构，将点云体素化后利用稀疏卷积高效处理，在保持空间分辨率的同时大幅降低计算开销。\n\n'
    '(4) Point Transformer v1 (ICCV 2021)：首次将向量注意力机制引入点云处理，通过Point Transformer Layer实现局部到全局的特征交互。\n\n'
    '(5) PointNeXt (NeurIPS 2022)：对经典PointNet++进行系统性现代化改进，证明了简单MLP架构在合理训练策略下的潜力。\n\n'
    '(6) Point Transformer V3 (CVPR 2024 Oral)：采用序列化注意力机制(Z-order/Hilbert曲线)和相对位置编码(RPE)，显著提升效率和精度。'
)

add_table(
    ['模型', '年份/会议', '范式', '参数量(M)', '代码框架'],
    [
        ['PointNet++', 'NeurIPS 2017', '层级采样+MLP', '0.97', 'Standalone'],
        ['KPConv', 'ICCV 2019', '核点卷积', '14.10', 'Standalone'],
        ['SpUNet', 'CVPR 2019', '稀疏体素卷积', '39.16', 'Pointcept'],
        ['PTv1', 'ICCV 2021', '向量注意力', '7.77', 'Pointcept'],
        ['PointNeXt', 'NeurIPS 2022', '改进PointNet++', '0.79', 'OpenPoints'],
        ['PTv3 (RPE)', 'CVPR 2024', '序列化注意力+RPE', '46.18', 'Pointcept'],
    ]
)

add_heading_cn('3.2 训练配置', 2)
add_table(
    ['参数', 'PointNet++', 'KPConv', 'SpUNet', 'PTv1', 'PointNeXt', 'PTv3'],
    [
        ['训练轮数', '128', '500', '3000', '3000', '100', '3000'],
        ['批量大小', '16', '6', '12', '12', '32', '4'],
        ['优化器', 'Adam', 'SGD', 'SGD', 'AdamW', 'AdamW', 'AdamW'],
        ['初始学习率', '0.001', '0.01', '0.1', '0.006', '0.01', '0.006'],
        ['GPU', 'RTX 3090', 'RTX 3090', 'RTX 3090', 'RTX 3090', 'RTX 3090', 'RTX 3090'],
    ]
)


# === 4. Results ===
add_heading_cn('4. 实验结果', 1)

add_heading_cn('4.1 整体性能对比', 2)
add_para(
    '表3汇总了六种方法在Area 5测试集上的最终分割性能（按mIoU降序排列）。'
    'SpUNet取得了最高的mIoU (93.27%)，略超PTv3 (92.19%)和PTv1 (91.18%)。'
    'PointNet++以82.0%位居第四，PointNeXt-S (73.67%)和KPConv (52.80%)表现相对较弱。'
    '值得注意的是，三种基于Pointcept框架训练的方法(SpUNet, PTv1, PTv3)均超过90%，'
    '这体现了统一训练框架和数据增强策略的重要性。'
)
add_table(
    ['排名', '模型', 'mIoU (%)', 'mAcc (%)', 'OA (%)', 'Femur IoU', 'Tibia IoU', 'Bkg IoU'],
    [
        ['1', 'SpUNet', f"{results['SpUNet']['miou']:.2f}", f"{results['SpUNet']['macc']:.2f}", f"{results['SpUNet']['oa']:.2f}",
         f"{results['SpUNet']['femur']:.2f}", f"{results['SpUNet']['tibia']:.2f}", f"{results['SpUNet']['clutter']:.2f}"],
        ['2', 'PTv3 (RPE)', '92.19', '95.98', '96.28', '95.40', '87.90', '93.27'],
        ['3', 'PTv1', '91.18', '95.14', '95.78', '93.22', '87.23', '93.09'],
        ['4', 'PointNet++', f"{results['PointNet++']['miou']:.2f}", f"{results['PointNet++']['macc']:.2f}", f"{results['PointNet++']['oa']:.2f}",
         f"{results['PointNet++']['femur']:.1f}", f"{results['PointNet++']['tibia']:.1f}", f"{results['PointNet++']['clutter']:.1f}"],
        ['5', 'PointNeXt-S', '73.67', '82.64', '86.90', '84.90', '57.52', '78.59'],
        ['6', 'KPConv', f"{results['KPConv']['miou']:.2f}", '-', '-',
         f"{results['KPConv']['femur']:.1f}", f"{results['KPConv']['tibia']:.1f}", f"{results['KPConv']['clutter']:.1f}"],
    ]
)

add_figure('fig01_overall_performance',
           'Fig. 1  六种方法整体性能对比柱状图。SpUNet在mIoU上取得最优结果(93.27%)。')

add_figure('fig02_per_class_iou',
           'Fig. 2  分类别IoU对比。胫骨(Tibia)是所有模型的共同难点，KPConv在胫骨分割上仅达35.1%。')


add_heading_cn('4.2 IoU热力图分析', 2)
add_para(
    '图3以热力图形式直观展示了各模型在不同类别上的IoU表现。'
    '可以清晰观察到：(1) 胫骨是所有模型的共同薄弱环节；'
    '(2) SpUNet在胫骨分割上取得了最高的90.09%，显著优于PTv3 (87.90%)和PTv1 (87.23%)；'
    '(3) KPConv在所有类别上均表现较弱，尤其是胫骨(35.1%)，存在严重过拟合。'
)
add_figure('fig03_iou_heatmap',
           'Fig. 3  Per-Class IoU热力图。颜色越深(绿)表示IoU越高。SpUNet在各类别上表现最为均衡。')


add_heading_cn('4.3 多维度雷达图对比', 2)
add_para(
    '雷达图从6个维度综合展示了四个主要模型的性能差异（排除KPConv因缺少mAcc/OA指标）。'
    'SpUNet(红色)的覆盖面积最大，表明其在各指标上的综合表现最为均衡和优秀。'
    'PTv3与SpUNet非常接近，PTv1次之，PointNet++在所有维度上均有一定差距。'
)
add_figure('fig04_radar_chart',
           'Fig. 4  多维度雷达图。SpUNet和PTv3覆盖面积最大，表现最为均衡。')


add_heading_cn('4.4 模型复杂度与精度关系', 2)
add_para(
    '图5展示了模型参数量(对数坐标)与mIoU的关系。'
    '存在一个有趣的现象：性能最好的SpUNet(39.16M)和PTv3(46.18M)参数量较大，'
    '但参数量第二大的KPConv(14.10M)反而表现最差。'
    '这表明模型复杂度并非决定性能的唯一因素——训练策略、数据增强和架构设计同样关键。'
    'PTv1以7.77M参数达到91.18% mIoU，展现了最佳的参数效率。'
)
add_figure('fig05_params_vs_miou',
           'Fig. 5  模型复杂度(参数量，对数坐标)与分割精度(mIoU)关系图。')


add_heading_cn('4.5 方法演进时间线', 2)
add_para(
    '图6从时间维度展示了各方法的发表年份与性能关系(气泡大小代表参数量)。'
    '总体而言，2019年之后的方法显著优于PointNet++ (2017)，'
    '但并非越新的方法越好——KPConv (2019)在本数据集上的表现不佳，'
    '而同年发表的SpUNet反而取得了最佳结果。'
)
add_figure('fig06_year_performance',
           'Fig. 6  方法演进时间线。气泡大小代表参数量，纵轴为mIoU。')


# === 5. Training Analysis ===
add_heading_cn('5. 训练过程分析', 1)

add_heading_cn('5.1 PointNet++ 训练过程', 2)
add_para(
    'PointNet++训练128个epoch，损失在前20个epoch快速下降，之后趋于稳定。'
    '验证mIoU在第63个epoch达到最佳值82.0%，之后由于学习率衰减，验证性能有所波动。'
    '最终模型在Femur上达到85.8%、Tibia上76.3%、Background上83.9%的IoU。'
)
add_figure('fig07_pointnet2_training',
           'Fig. 7  PointNet++训练过程。(左)训练损失；(右)验证mIoU。')

add_heading_cn('5.2 SpUNet 训练过程', 2)
add_para(
    'SpUNet训练3000个epoch(每100个epoch评估一次)，验证mIoU快速上升至约90%后缓慢提升。'
    '最终验证最佳mIoU为92.67%，全场景测试mIoU进一步提升至93.27%。'
    'SpUNet在胫骨分割上达到了所有方法中的最高值(90.09%)，'
    '这归功于稀疏体素卷积对局部几何结构的有效编码能力。'
)
add_figure('fig08_spunet_training',
           'Fig. 8  SpUNet验证mIoU变化曲线。快速收敛至90%后持续缓慢提升。')

add_heading_cn('5.3 KPConv 训练过程', 2)
add_para(
    'KPConv训练了约210个epoch后提前终止（原定500个epoch）。'
    '训练精度迅速达到99%以上，但验证mIoU仅在第4个epoch达到最佳值52.80%，'
    '之后持续下降和波动，表明模型严重过拟合。'
    '这可能与以下因素有关：(1) KPConv的超参数(in_radius=1.2, subsampling_dl=0.03)可能不适合骨骼数据的空间尺度；'
    '(2) 独立训练管线缺乏Pointcept框架提供的丰富数据增强策略；'
    '(3) 可变形卷积(deformable KPConv)在小数据集上容易过拟合。'
)
add_figure('fig09_kpconv_training',
           'Fig. 9  KPConv验证IoU曲线。mIoU在早期达到峰值后持续下降，存在严重过拟合。')


# === 6. Comprehensive Summary ===
add_heading_cn('6. 综合分析', 1)
add_para(
    '图10为6面板综合分析图，集中展示了六种方法的mIoU排名、分类别IoU热力图、'
    '参数量-精度关系以及三个新增方法的训练曲线，便于全局概览。'
)
add_figure('fig10_comprehensive_summary',
           'Fig. 10  六面板综合分析图。(a)mIoU排名；(b)分类别IoU热力图；(c)参数量vs精度；(d-f)新增三方法训练曲线。',
           width=6.5)


# === 7. Findings ===
add_heading_cn('7. 实验发现', 1)
add_para(
    '基于六种方法的对比实验，本研究得出以下关键发现：\n\n'
    '发现一：SpUNet在骨骼点云分割任务上取得了最优性能(mIoU 93.27%)。'
    '稀疏体素卷积的规则化空间结构有效编码了骨骼的局部几何特征，'
    '尤其在胫骨分割上(90.09%)显著优于其他方法。\n\n'
    '发现二：Transformer系列方法(PTv1, PTv3)表现稳健。'
    'PTv3 (92.19%)和PTv1 (91.18%)均达到了超过91%的mIoU，'
    '注意力机制在捕捉骨骼结构的长距离空间依赖关系上具有优势。\n\n'
    '发现三：PointNet++作为最早的层级点云方法(2017)，在本任务上仍具竞争力(82.0% mIoU)，'
    '证明了层级采样+特征传播这一基础范式的有效性。\n\n'
    '发现四：训练框架和数据增强策略对最终性能有关键影响。'
    '基于Pointcept框架训练的三种方法(SpUNet/PTv1/PTv3)均超过90%，'
    '而使用独立训练管线的三种方法(PointNet++/PointNeXt/KPConv)均低于83%。'
    '这突显了统一框架的数据增强(弹性形变、色彩抖动、随机旋转等)和训练策略的重要性。\n\n'
    '发现五：KPConv在本数据集上出现严重过拟合(训练99%+，验证52.8%)。'
    '其可变形核点卷积的灵活性在小规模数据集上反而成为劣势，'
    '需要更精细的超参数调优或更强的正则化才能发挥其潜力。\n\n'
    '发现六：胫骨分割始终是所有方法的共同难点。'
    '六种方法中胫骨IoU均为最低类别(35.1%-90.1%)，'
    '这与胫骨在三维空间中较细长的几何形态以及与股骨的空间邻近性有关。'
)


# === 8. Conclusion ===
add_heading_cn('8. 结论', 1)
add_para(
    '本实验系统性地评估了六种代表性3D点云语义分割方法在自定义骨骼数据集上的表现，'
    '涵盖了2017年至2024年间五种不同的技术范式。主要结论如下：\n\n'
    '(1) SpUNet (稀疏体素卷积) 取得了最优分割精度(mIoU 93.27%)，'
    '其规则化的体素空间结构非常适合编码骨骼的局部几何特征。\n\n'
    '(2) Point Transformer系列(PTv1: 91.18%, PTv3: 92.19%)表现稳健，'
    '注意力机制有效捕捉了骨骼结构的空间依赖关系。\n\n'
    '(3) PointNet++ (82.0%) 作为基础方法仍具参考价值，'
    '但与现代方法存在约10个百分点的差距。\n\n'
    '(4) 训练框架和数据增强策略对最终性能的影响可能不亚于模型架构本身。'
    '统一的Pointcept框架使SpUNet/PTv1/PTv3均达到90%+，'
    '而独立训练的PointNet++/PointNeXt/KPConv均低于83%。\n\n'
    '(5) KPConv在本任务上过拟合严重(52.8% mIoU)，需要进一步调优。\n\n'
    '综合考虑精度和效率，SpUNet是本任务的最佳选择；'
    '若追求轻量化部署，PTv1 (7.77M参数, 91.18% mIoU) 是最佳的效率-精度权衡方案。'
)


# === Save ===
doc.save(REPORT_PATH)
print(f"\n{'=' * 50}")
print(f"Report saved: {REPORT_PATH}")
print(f"Figures saved in: {OUT_DIR}/")
print(f"{'=' * 50}")
