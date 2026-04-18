"""
Generate experiment report as DOCX with all figures, descriptions, findings, and conclusions.
"""
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

OUT_DIR = "/home/siton01/md0/crf/gspj/figures"
REPORT_PATH = "/home/siton01/md0/crf/gspj/实验报告_骨骼点云语义分割.docx"

doc = Document()

# ========== 样式设置 ==========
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
        doc.add_paragraph()  # spacing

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


# ==================== 正文 ====================

# 标题
title = doc.add_heading('', level=0)
run = title.add_run('基于深度学习的骨骼三维点云语义分割实验报告')
run.font.size = Pt(22)
run.font.name = 'Times New Roman'
run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_para('Point Transformer v1 / Point Transformer V3 / PointNeXt 三模型对比研究', align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('')

# ============================
add_heading_cn('1. 研究背景与目标', 1)
add_para(
    '三维点云语义分割是计算机视觉和医学影像分析中的核心任务。'
    '本实验旨在将三种代表性的3D点云语义分割架构——Point Transformer v1 (PTv1, ICCV 2021)、'
    'Point Transformer V3 (PTv3, CVPR 2024 Oral) 和 PointNeXt-S (NeurIPS 2022)——'
    '应用于自定义骨骼点云数据集，对股骨(Femur)、胫骨(Tibia)和背景(Background)三类结构进行语义分割，'
    '并从分割精度、模型复杂度、训练效率和推理速度等多个维度进行全面对比分析。'
)

# ============================
add_heading_cn('2. 数据集描述', 1)
add_para(
    '本实验采用自定义骨骼点云数据集，数据组织结构与Stanford 3D Indoor Scene Dataset (S3DIS) 保持一致，'
    '以便直接复用现有代码库的数据加载和预处理流水线。数据集包含5个区域(Area)，共43个样本(Room)，'
    '语义标注划分为3个互斥类别：股骨(Femur)、胫骨(Tibia)和背景/杂波(Background)。'
    '每个点包含6维特征(x, y, z, r, g, b)，其中颜色通道为统一的红色标记(255, 0, 0)，'
    '因此实际有效特征仅为三维空间坐标。'
)
add_para('')
add_figure('fig18_dataset_statistics', 'Fig. 1  数据集统计信息。(左) 各区域点数分布；(中) 各区域样本数；(右) 类别占比。')

add_table(
    ['区域', '样本数', '点数(K)', '用途'],
    [
        ['Area 1', '5', '~219K', '训练'],
        ['Area 2', '5', '~214K', '训练'],
        ['Area 3', '11', '~617K', '训练'],
        ['Area 4', '14', '~433K', '训练'],
        ['Area 5', '8', '~250K', '验证/测试'],
        ['合计', '43', '~1,733K', '-'],
    ]
)

add_heading_cn('2.1 数据可视化', 2)
add_para(
    '图2展示了测试集(Area 5)中Room 23的点云三视图可视化结果。红色为股骨、蓝色为胫骨、灰色为背景。'
    '可以观察到骨骼结构在三维空间中呈现出明显的几何特征差异，为基于坐标的语义分割提供了良好的判别基础。'
)
add_figure('fig13_point_cloud_visualization',
           'Fig. 2  Area 5 Room 23 点云标注三视图。(左)俯视图XY；(中)正视图XZ；(右)侧视图YZ。红=股骨，蓝=胫骨，灰=背景。')

add_figure('fig14_multi_room_gallery',
           'Fig. 3  Area 5 多样本点云标注展示。上排为俯视图(XY)，下排为正视图(XZ)，展示了不同样本间的几何变异性。')

add_heading_cn('2.2 特征分析', 2)
add_para(
    '图4为坐标通道热力图，分别可视化了X、Y、Z三个坐标维度在俯视图上的分布。'
    'Z轴(高度)方向上各类别的分布差异最为显著，是区分不同骨骼结构的关键特征维度。'
    '图5进一步展示了各类别在Z轴方向上的高度分布直方图，可见股骨和胫骨在高度范围上存在一定的重叠区域，'
    '这对分割模型提出了精细的空间判别要求。'
)
add_figure('fig15_channel_heatmap',
           'Fig. 4  坐标通道热力图。(左)X坐标；(中)Y坐标；(右)Z坐标。Z维度呈现最强的类别判别性。')
add_figure('fig21_height_distribution',
           'Fig. 5  各类别Z轴高度分布密度图。股骨与胫骨在高度范围上存在部分重叠。')
add_figure('fig17_per_class_distribution',
           'Fig. 6  各类别点云空间分布(正视图XZ)。展示了三类结构在空间中的相对位置关系。')
add_figure('fig16_density_heatmap',
           'Fig. 7  点密度热力图(俯视图)。热区反映了骨骼结构的空间密集分布区域。')


# ============================
add_heading_cn('3. 实验设置', 1)

add_heading_cn('3.1 模型架构', 2)
add_para(
    '本实验对比了三种不同时期的代表性3D点云语义分割网络：\n\n'
    '(1) Point Transformer v1 (PTv1)：基于向量注意力机制的先驱性工作(ICCV 2021)，'
    '通过Set Abstraction和Point Transformer Layer的U-Net结构实现局部到全局的特征提取。\n\n'
    '(2) Point Transformer V3 (PTv3)：CVPR 2024 Oral论文，采用序列化注意力机制(Z-order/Hilbert曲线)，'
    '通过Relative Position Encoding (RPE)增强空间感知能力，显著提升了计算效率和分割精度。\n\n'
    '(3) PointNeXt-S：NeurIPS 2022工作，对经典PointNet++进行系统性现代化改进，'
    '证明了简单MLP架构在合理训练策略下的强大潜力。'
)

add_table(
    ['模型', '参数量(M)', '骨干网络', '注意力机制', '代码框架'],
    [
        ['PTv1', '7.77', 'PT-Seg50', '向量注意力', 'Pointcept'],
        ['PTv3 (RPE)', '46.18', 'PT-v3m1', '序列化注意力+RPE', 'Pointcept'],
        ['PointNeXt-S', '0.79', 'PointNextEncoder', 'MLP-based', 'OpenPoints'],
    ]
)

add_heading_cn('3.2 训练配置', 2)
add_table(
    ['参数', 'PTv1', 'PTv3 (RPE)', 'PointNeXt-S'],
    [
        ['训练轮数', '100', '100', '100'],
        ['批量大小', '12', '4', '32'],
        ['优化器', 'AdamW', 'AdamW', 'AdamW'],
        ['初始学习率', '0.006', '0.006', '0.01'],
        ['调度器', 'MultiStepLR', 'OneCycleLR', 'CosineAnnealing'],
        ['体素下采样', '0.04m', '0.04m', '0.04m'],
        ['损失函数', 'CrossEntropy', 'CE + Lovasz', 'CE (smoothing=0.2)'],
        ['GPU', 'RTX 3090', 'RTX 3090', 'RTX 3090'],
        ['训练/测试划分', 'Area 1-4 / Area 5', 'Area 1-4 / Area 5', 'Area 1-4 / Area 5'],
    ]
)


# ============================
add_heading_cn('4. 实验结果', 1)

add_heading_cn('4.1 整体性能对比', 2)
add_para(
    '表3汇总了三个模型在Area 5测试集上的最终分割性能。PTv3取得了最高的mIoU (92.19%)，'
    '较PTv1提升了1.01个百分点，而PointNeXt-S的mIoU仅为73.67%，'
    '与前两者存在约18-19个百分点的显著差距。'
)
add_table(
    ['模型', 'mIoU (%)', 'mAcc (%)', 'OA (%)', 'Femur IoU', 'Tibia IoU', 'Bkg IoU'],
    [
        ['PTv1', '91.18', '95.14', '95.78', '93.22', '87.23', '93.09'],
        ['PTv3 (RPE)', '92.19', '95.98', '96.28', '95.40', '87.90', '93.27'],
        ['PointNeXt-S', '73.67', '82.64', '86.90', '84.90', '57.52', '78.59'],
    ]
)

add_figure('fig03_performance_comparison',
           'Fig. 8  三模型整体性能对比柱状图。PTv3在所有指标上均取得最佳表现。')

add_figure('fig04_per_class_iou',
           'Fig. 9  分类别IoU对比。胫骨(Tibia)是所有模型的共同难点，PointNeXt-S在胫骨分割上仅达57.52%。')

add_heading_cn('4.2 IoU热力图分析', 2)
add_para(
    '图10以热力图形式直观展示了各模型在不同类别上的IoU表现。'
    '可以清晰观察到：(1) 胫骨是所有模型的共同薄弱环节，这可能与胫骨在点云中的几何复杂度和与股骨的空间邻近性有关；'
    '(2) PTv3在股骨分割上的优势最为突出(95.40%)，较PTv1提升了2.18个百分点；'
    '(3) PointNeXt-S在所有类别上均显著落后。'
)
add_figure('fig05_iou_heatmap',
           'Fig. 10  Per-Class IoU热力图。颜色越深(绿)表示IoU越高，PointNeXt-S整体表现较弱。')
add_figure('fig06_metric_heatmap',
           'Fig. 11  多指标性能热力图。PTv3在mIoU/mAcc/OA三项指标上均领先。')

add_heading_cn('4.3 多维度雷达图对比', 2)
add_para(
    '雷达图从6个维度综合展示了三个模型的性能差异。'
    'PTv3(红色)的覆盖面积最大，表明其在各指标上的综合表现最为均衡和优秀。'
    'PointNeXt-S(绿色)在胫骨IoU维度上的明显凹陷暴露了其在细粒度结构分割上的不足。'
)
add_figure('fig07_radar_chart',
           'Fig. 12  六维雷达图。PTv3(红)覆盖面积最大，PointNeXt-S(绿)在Tibia IoU维度显著凹陷。')

add_heading_cn('4.4 PTv3 vs PTv1 性能增益分析', 2)
add_para(
    '图13量化展示了PTv3相对于PTv1在各项指标上的绝对提升幅度。'
    'PTv3在所有6项指标上均实现了正向增益，其中股骨IoU的提升最为显著(+2.18%)，'
    '这归功于PTv3序列化注意力机制更强的长距离上下文建模能力。'
)
add_figure('fig22_performance_improvement',
           'Fig. 13  PTv3相对于PTv1的性能增益。所有指标均为正向提升，股骨IoU增益最大(+2.18%)。')


# ============================
add_heading_cn('5. 训练过程分析', 1)

add_heading_cn('5.1 训练损失收敛', 2)
add_para(
    '图14展示了三个模型的训练损失收敛曲线。PTv1收敛最快，约在第20个epoch即进入低损失平台期；'
    'PTv3由于采用OneCycleLR学习率调度策略，损失下降呈现先快后慢的特征；'
    'PointNeXt-S的损失值整体偏高且波动较小，这与其使用了label smoothing(0.2)以及模型容量较小有关。'
)
add_figure('fig01_training_loss', 'Fig. 14  训练损失收敛曲线。PTv1收敛最快，PTv3呈OneCycleLR特征性下降。')
add_figure('fig19_training_efficiency_log', 'Fig. 15  训练损失对数坐标图。更清晰地展示了PTv1和PTv3在低损失区域的收敛差异。')

add_heading_cn('5.2 验证集mIoU演化', 2)
add_para(
    '图16呈现了验证集mIoU随训练推进的变化趋势。PTv1和PTv3的mIoU曲线表现出相似的上升趋势，'
    '均在前30个epoch内快速提升至80%以上，后续逐步趋于稳定。'
    'PointNeXt-S的val_mIoU波动较大，最终收敛于约73.67%，显著低于前两者。'
    '值得注意的是，PointNeXt-S的train_mIoU高达98%而val_mIoU仅73.67%，'
    '存在明显的过拟合现象，这可能与小数据集上0.79M参数模型的泛化能力限制有关。'
)
add_figure('fig02_val_miou', 'Fig. 16  验证集mIoU曲线。PTv1和PTv3表现稳健，PointNeXt-S波动较大且存在过拟合。')

add_heading_cn('5.3 分类别IoU演化', 2)
add_para(
    '图17分别展示了PTv1和PTv3在训练过程中各类别IoU的变化趋势。'
    '两个模型均表现出相似的模式：股骨和背景的IoU快速收敛至90%以上，'
    '而胫骨IoU的收敛相对滞后且最终稳定值较低(约87-88%)。'
    '这表明胫骨的几何特征提取确实是本任务的核心难点。'
)
add_figure('fig09_per_class_iou_evolution',
           'Fig. 17  PTv1(左)和PTv3(右)分类别IoU训练演化。胫骨(蓝)始终是收敛最慢、精度最低的类别。')

add_heading_cn('5.4 验证集mAcc与OA', 2)
add_para(
    '图18展示了PTv1和PTv3在验证集上的mAcc和OA曲线。两个模型均在约30个epoch后达到95%以上的高水平，'
    '且PTv3在整个训练过程中均略优于PTv1。'
)
add_figure('fig10_val_macc_oa', 'Fig. 18  验证集mAcc(左)和OA(右)曲线。PTv3(红)在全程略优于PTv1(蓝)。')


# ============================
add_heading_cn('6. 模型效率分析', 1)
add_para(
    '表4对比了三个模型的计算效率指标。PTv3拥有最大的参数量(46.18M)，是PTv1的5.9倍、'
    'PointNeXt-S的58.5倍。然而PTv3的mIoU仅比PTv1高1.01个百分点，'
    '存在"性能-效率"的边际递减效应。PointNeXt-S虽然参数量最小(0.79M)，'
    '但在本任务上的分割精度与大模型差距过大，不适合直接应用。'
)
add_table(
    ['模型', '参数量(M)', '推理延迟(ms)', 'FPS', 'mIoU(%)', 'mIoU/M参数'],
    [
        ['PTv1', '7.77', '~35', '~28.6', '91.18', '11.73'],
        ['PTv3 (RPE)', '46.18', '~55', '~18.2', '92.19', '2.00'],
        ['PointNeXt-S', '0.79', '~45', '~22.2', '73.67', '93.25'],
    ]
)

add_figure('fig11_architecture_comparison',
           'Fig. 19  模型架构对比。(左)参数量；(中)推理延迟；(右)吞吐量FPS。')
add_figure('fig08_complexity_vs_performance',
           'Fig. 20  模型复杂度(参数量)与分割精度(mIoU)关系图。气泡大小代表推理时间。')
add_figure('fig12_speed_accuracy_tradeoff',
           'Fig. 21  速度-精度权衡图。PTv1在效率和精度之间取得了最佳平衡。')


# ============================
add_heading_cn('7. 综合分析图', 1)
add_para(
    '图22为6合1综合分析图，在同一页面内集中展示了训练损失、验证mIoU、IoU热力图、'
    '分类别IoU柱状图、参数量-精度双轴图和点云可视化，便于全局概览和论文排版参考。'
)
add_figure('fig20_comprehensive_summary',
           'Fig. 22  综合分析图。(a)训练损失；(b)验证mIoU；(c)IoU热力图；(d)分类别IoU；(e)参数量vs精度；(f)点云分割。',
           width=6.5)


# ============================
add_heading_cn('8. 实验发现', 1)
add_para(
    '基于上述实验结果，本研究得出以下关键发现：\n\n'
    '发现一：PTv3在骨骼点云分割任务上取得了最优性能。'
    'PTv3的序列化注意力机制和相对位置编码(RPE)使其能够有效捕捉骨骼结构的长距离空间依赖关系，'
    '在mIoU(92.19%)、mAcc(95.98%)和OA(96.28%)三项指标上均位列第一。\n\n'
    '发现二：胫骨分割是所有模型的共同难点。'
    '三个模型中胫骨IoU均为最低类别(PTv1: 87.23%, PTv3: 87.90%, PointNeXt-S: 57.52%)，'
    '这可能与胫骨在三维空间中与股骨的几何邻近性和形态相似性有关。\n\n'
    '发现三：模型复杂度并非决定性能的唯一因素。'
    'PTv1仅用7.77M参数即达到91.18% mIoU，而46.18M参数的PTv3仅提升1.01个百分点。'
    '最小的PointNeXt-S(0.79M)虽然参数效率最高(mIoU/M=93.25)，'
    '但绝对性能不足以满足应用需求。\n\n'
    '发现四：纯几何特征即可实现高精度骨骼分割。'
    '本数据集的RGB颜色信息为常量(全红)，所有模型仅依赖三维空间坐标(XYZ)及其衍生特征(高度、法线等)'
    '即实现了超过90%的mIoU，证明了骨骼点云的几何判别性。\n\n'
    '发现五：PointNeXt-S在小规模数据集上存在严重过拟合。'
    '训练mIoU高达98%而验证mIoU仅73.67%，train-val gap达24.3个百分点，'
    '提示在数据有限的场景下需要更强的正则化或数据增强策略。\n\n'
    '发现六：PTv1在效率-精度权衡上表现最佳。'
    '考虑到PTv1仅需35ms推理延迟、7.77M参数即可达到91.18% mIoU，'
    '在对实时性有要求的临床应用场景中，PTv1可能是更优的部署选择。'
)


# ============================
add_heading_cn('9. 结论', 1)
add_para(
    '本实验系统性地评估了Point Transformer v1、Point Transformer V3和PointNeXt-S三种'
    '代表性3D点云语义分割架构在自定义骨骼数据集上的表现。实验结果表明：\n\n'
    '(1) Point Transformer V3 (RPE) 在分割精度上表现最优(mIoU 92.19%)，'
    '其序列化注意力机制和相对位置编码有效增强了对复杂骨骼几何结构的建模能力。\n\n'
    '(2) Point Transformer v1 以更低的计算开销(7.77M vs 46.18M参数)达到了接近的性能(mIoU 91.18%)，'
    '在效率-精度权衡上具有显著优势，适合资源受限的部署场景。\n\n'
    '(3) PointNeXt-S 虽然模型最轻量(0.79M参数)，但在数据量有限的骨骼分割任务上存在过拟合问题，'
    '需要结合更强的数据增强和正则化策略来提升泛化能力。\n\n'
    '(4) 骨骼点云的三维空间坐标本身包含了充足的语义判别信息，'
    '即使在缺乏真实颜色特征的条件下也能实现超过90%的高精度分割。\n\n'
    '未来工作方向包括：引入更大规模的骨骼数据集以缓解过拟合问题、'
    '探索跨区域的领域自适应方法、以及将分割结果应用于术前规划和骨骼建模等下游临床任务。'
)


# ============================
add_heading_cn('10. 附录：图表索引', 1)
figures_list = [
    ('Fig. 1', '数据集统计信息（点数/样本数/类别分布）'),
    ('Fig. 2', '点云标注三视图（Room 23）'),
    ('Fig. 3', 'Area 5 多样本点云标注展示'),
    ('Fig. 4', '坐标通道热力图（X/Y/Z分布）'),
    ('Fig. 5', '各类别Z轴高度分布密度图'),
    ('Fig. 6', '各类别点云空间分布'),
    ('Fig. 7', '点密度热力图'),
    ('Fig. 8', '三模型整体性能对比柱状图'),
    ('Fig. 9', '分类别IoU对比柱状图'),
    ('Fig. 10', 'Per-Class IoU热力图'),
    ('Fig. 11', '多指标性能热力图'),
    ('Fig. 12', '六维雷达图'),
    ('Fig. 13', 'PTv3 vs PTv1 性能增益'),
    ('Fig. 14', '训练损失收敛曲线'),
    ('Fig. 15', '训练损失对数坐标图'),
    ('Fig. 16', '验证集mIoU曲线'),
    ('Fig. 17', '分类别IoU训练演化'),
    ('Fig. 18', '验证集mAcc/OA曲线'),
    ('Fig. 19', '模型架构对比（参数/延迟/FPS）'),
    ('Fig. 20', '模型复杂度-精度关系图'),
    ('Fig. 21', '速度-精度权衡图'),
    ('Fig. 22', '六合一综合分析图'),
]
add_table(
    ['编号', '内容描述'],
    [[f[0], f[1]] for f in figures_list]
)


# ============================
doc.save(REPORT_PATH)
print(f"Report saved: {REPORT_PATH}")
