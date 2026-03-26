# UA-MambaSeg

**Uncertainty-Aware Diverse-Scan Mamba for Scribble-Supervised Medical Image Segmentation**

> 本科毕业设计项目 | PyTorch 实现

## 方法概述

UA-MambaSeg 提出了一种基于 Vision Mamba (VMamba) 的弱监督医学图像分割方法，仅使用稀疏涂鸦标注进行训练。

**核心创新点：**

1. **多样化扫描双分支架构 (Diverse-Scan Dual-Branch)**
   - Branch-H（学生）: 水平+垂直 (HV) 扫描方向
   - Branch-D（教师）: 对角线+反对角线 (DA) 扫描方向
   - 推理时仅使用 Branch-H，无额外计算开销

2. **不确定性估计模块 (UEM)**
   - 利用双分支预测差异量化像素级不确定性
   - 高不确定性区域降低伪标签权重，抑制噪声传播

3. **亲和力引导标签传播 (ALP)**
   - 基于特征相似度将涂鸦标注传播到未标记像素
   - 结合不确定性加权生成高质量伪标签

4. **渐进式调度策略 (Progressive Scheduling)**
   - 伪标签损失权重随训练逐步增加
   - 模型先学习确定性区域，再逐步扩展

## 项目结构

```
UA-MambaSeg/
├── configs/
│   ├── word.yaml              # WORD 数据集配置
│   ├── acdc.yaml              # ACDC 数据集配置
│   └── ablation.yaml          # 消融实验配置
├── data/
│   ├── dataset.py             # WORDDataset / WORDDatasetH5 / ACDCDataset
│   ├── augmentation.py        # 数据增强（翻转/旋转/缩放/弹性变形）
│   └── scribble_gen.py        # 涂鸦标注在线生成
├── models/
│   ├── ua_mambaseg.py         # UA-MambaSeg 主模型
│   ├── encoder.py             # VMamba 编码器（4 级 VSS Block）
│   ├── decoder.py             # U-Net 解码器（跳跃连接）
│   ├── vss_block.py           # Visual State Space Block
│   ├── ss2d.py                # SS2D 选择性扫描（HV/DA + CUDA 内核加速）
│   ├── uem.py                 # 不确定性估计模块
│   ├── alp.py                 # 亲和力标签传播
│   └── baselines/
│       └── unet.py            # U-Net Baseline
├── losses/
│   ├── total_loss.py          # 总损失（PartialCE + WeightedCE + Consistency）
│   ├── partial_ce.py          # 部分交叉熵（仅涂鸦标记像素）
│   └── weighted_ce.py         # 不确定性加权交叉熵
├── utils/
│   ├── metrics.py             # Dice / HD95 / ASD / Params / FLOPs / FPS
│   ├── logger.py              # TensorBoard 日志
│   └── visualize.py           # 分割结果可视化 + 不确定性图
├── scripts/
│   ├── preprocess_word.py     # WORD NIfTI → H5 预处理
│   ├── run_baselines.sh       # 一键运行所有 Baseline 对比实验
│   ├── run_ablation.sh        # 一键运行所有消融实验
│   ├── run_eval.sh            # 评估脚本
│   └── run_train.sh           # 训练脚本
├── train.py                   # 统一训练入口
├── evaluate.py                # 评估 + LaTeX 表格导出
├── predict.py                 # 单张推理
├── demo_gradio.py             # Gradio 交互式 Demo
└── requirements.txt           # 依赖列表
```

## 环境配置

```bash
# 1. 创建 conda 环境
conda create -n uamamba python=3.10 -y
conda activate uamamba

# 2. 安装 PyTorch（需与 CUDA 版本匹配）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 安装 mamba-ssm CUDA 内核（需要与 PyTorch 版本 ABI 兼容）
pip install causal-conv1d==1.6.0
pip install mamba-ssm==2.3.0

# 4. 安装其余依赖
pip install -r requirements.txt
pip install thop  # FLOPs 计算
```

## 数据准备

### WORD 数据集

WORD (Whole abdomen ORgan segmentation Dataset) 包含 150 例腹部 CT，16 个器官类别。

1. 从 [Google Drive](https://drive.google.com/drive/folders/16qwlCxH7XtJD9MyPnAbmY4ATxu2mKu67) 下载 `WORD-V0.1.0.zip`
2. 解压（密码：`word@uestc`）：

```bash
mkdir -p data/WORD
7z x -p"word@uestc" WORD-V0.1.0.zip -o./data/WORD
# 如果解压后有嵌套目录，整理一下
mv data/WORD/WORD-V0.1.0/* data/WORD/ && rm -rf data/WORD/WORD-V0.1.0
```

3. 预处理（NIfTI 512x512 → H5 256x256，约 10 分钟）：

```bash
python scripts/preprocess_word.py --data_root ./data/WORD --target_size 256
```

预处理完成后目录结构：
```
data/WORD/
├── imagesTr/          # 100 个训练 NIfTI
├── labelsTr/          # 100 个训练标签
├── scribblesTr/       # 100 个官方涂鸦标注
├── imagesVal/         # 20 个验证 NIfTI
├── labelsVal/         # 20 个验证标签
├── imagesTs/          # 30 个测试 NIfTI
├── dataset.json       # 数据集元信息
└── processed_h5/      # 预处理后的 H5 文件（自动生成）
    ├── train/         # word_0002.h5 ... (256x256, 含 scribble)
    └── val/           # word_0100.h5 ...
```

## 训练

### 主模型训练（UA-MambaSeg）

```bash
python train.py --config configs/word.yaml --gpu 0
```

### Baseline 训练

```bash
# U-Net + 全监督（性能上界）
python train.py --config configs/word.yaml --model unet_fullsup --gpu 0

# U-Net + 涂鸦 Partial CE（性能下界）
python train.py --config configs/word.yaml --model unet_parce --gpu 0

# VMamba + 全监督（骨干网络上界）
python train.py --config configs/word.yaml --model vmamba_fullsup --gpu 0
```

### 一键运行所有 Baseline + 主模型

```bash
bash scripts/run_baselines.sh word 0
# 输出: results/word/comparison/ (含 LaTeX 表格)
```

### 消融实验

```bash
# 单个消融
python train.py --config configs/word.yaml --ablation same_scan --gpu 0   # abl-1: 去多样化扫描
python train.py --config configs/word.yaml --ablation no_uem --gpu 0      # abl-2: 去 UEM
python train.py --config configs/word.yaml --ablation no_alp --gpu 0      # abl-3: 去 ALP
python train.py --config configs/word.yaml --ablation no_rampup --gpu 0   # abl-4: 去渐进调度
python train.py --config configs/word.yaml --ablation single_branch --gpu 0 # abl-5: 单分支

# 一键运行全部 6 组消融（含 full baseline）
bash scripts/run_ablation.sh word 0
# 输出: results/word/ablation/
```

### 消融实验说明

| 编号 | 名称 | 消融内容 | 验证的创新点 |
|------|------|---------|-------------|
| full | 完整模型 | 无消融 | - |
| abl_1 | same_scan | 两分支都用 HV 扫描 | 多样化扫描方向的作用 |
| abl_2 | no_uem | 移除不确定性估计 | UEM 模块的作用 |
| abl_3 | no_alp | 移除亲和力标签传播 | ALP 模块的作用 |
| abl_4 | no_rampup | 伪标签从 epoch 0 使用 | 渐进式调度的作用 |
| abl_5 | single_branch | 仅保留 Branch-H | 双分支架构的作用 |

## 评估

### 单模型评估

```bash
python evaluate.py \
    --config configs/word.yaml \
    --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth \
    --gpu 0
```

### 评估并生成可视化

```bash
python evaluate.py \
    --config configs/word.yaml \
    --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth \
    --save_vis --num_vis 30 \
    --output_dir results/word/ua_mambaseg \
    --gpu 0
```

### 导出论文 LaTeX 表格

当 `results/word/comparison/` 下已有多个模型的 `*_results.json` 后：

```bash
python evaluate.py \
    --config configs/word.yaml \
    --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth \
    --output_dir results/word/comparison \
    --export_table \
    --gpu 0
```

生成文件：
- `results_table.csv` — 所有方法对比（CSV 格式）
- `results_table.tex` — 主对比表（LaTeX）
- `per_organ_dice.tex` — 逐器官 Dice 表（LaTeX）

### 评估指标

| 指标 | 说明 |
|------|------|
| **DSC (Dice)** | Dice 相似系数，越高越好 |
| **HD95** | 95% Hausdorff 距离（mm），越低越好 |
| **ASD** | 平均表面距离（mm），越低越好 |
| **Params** | 模型参数量（M） |
| **FLOPs** | 浮点运算量（G） |
| **FPS** | 推理速度（帧/秒） |

## 推理与可视化

### 单张图像推理

```bash
python predict.py \
    --config configs/word.yaml \
    --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth \
    --input path/to/image.nii.gz \
    --output predictions/
```

### Gradio 交互式 Demo

```bash
python demo_gradio.py \
    --config configs/word.yaml \
    --checkpoint experiments/word/ua_mambaseg/checkpoints/best_model.pth
# 浏览器打开 http://localhost:7860
```

### TensorBoard 训练曲线

```bash
tensorboard --logdir experiments/word/ --port 6006
# 浏览器打开 http://localhost:6006
```

## 论文实验复现流程

完整复现所有实验的推荐流程：

```bash
# Step 0: 环境 & 数据准备
conda activate uamamba
cd /hy-tmp/UA-MambaSeg
python scripts/preprocess_word.py --data_root ./data/WORD

# Step 1: 运行所有 Baseline 对比实验（约 4×200 epoch）
bash scripts/run_baselines.sh word 0

# Step 2: 运行所有消融实验（约 6×200 epoch）
bash scripts/run_ablation.sh word 0

# Step 3: 查看结果
cat results/word/comparison/results_table.csv
cat results/word/ablation/results_table.csv

# Step 4: LaTeX 表格已自动生成在 results/ 目录下
```

## 预期实验结果

### 对比实验

| 方法 | 监督方式 | 说明 |
|------|---------|------|
| U-Net + Full Sup | 全标注 | 性能上界 |
| U-Net + Partial CE | 涂鸦 | 性能下界 |
| VMamba + Full Sup | 全标注 | 骨干网络上界 |
| **UA-MambaSeg (Ours)** | **涂鸦** | **仅用涂鸦接近全监督** |

### 论文图表清单

| 图表 | 来源 | 说明 |
|------|------|------|
| 主对比表 | `results/word/comparison/results_table.tex` | Table 1 |
| 逐器官 Dice | `results/word/comparison/per_organ_dice.tex` | Table 2 |
| 消融实验表 | `results/word/ablation/` | Table 3 |
| 可视化对比图 | `results/word/*/visualizations/` | Figure |
| 训练曲线 | TensorBoard `experiments/word/*/logs/` | Figure |

## 毕设终版与仓库快照

最后一轮训练相关的代码说明、随附日志与评估目录见 **[FINAL_RUN.md](./FINAL_RUN.md)**。  
模型权重（`*.pth`）与 `experiments/` 默认不纳入版本控制，见 `.gitignore`。

## 引用

如果本项目对你有帮助，请引用：

```bibtex
@misc{ua_mambaseg2026,
    title={UA-MambaSeg: Uncertainty-Aware Diverse-Scan Mamba for 
           Scribble-Supervised Medical Image Segmentation},
    year={2026}
}
```

## 致谢

- [VMamba](https://github.com/MzeroMiko/VMamba) — Vision Mamba 架构
- [mamba-ssm](https://github.com/state-spaces/mamba) — Selective State Space Model CUDA 内核
- [WORD](https://github.com/HiLab-git/WORD) — 全腹部器官分割数据集
