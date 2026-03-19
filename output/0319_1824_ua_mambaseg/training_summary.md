# 训练总结 — 0318_1152_ua_mambaseg

## 基本信息
- **模型**: UA-MambaSeg（双分支 Mamba + UEM + ALP）
- **数据集**: WORD（16器官腹部CT）
- **监督方式**: 涂鸦弱监督（Scribble）
- **参数量**: 27.14M | FLOPs: 42.42G | FPS: 30.8
- **训练时间**: 96 epoch（早停，patience=40）
- **最佳验证 Dice**: 0.6626（epoch 56）

## 配置
- batch_size: 8 + gradient_accumulation×2（等效 bs=16）
- lr: 8e-5（warmup 10 epoch，CosineAnnealing）
- lambda_pseudo_max: 0.6 | pseudo_conf_low: 0.55
- 小器官 2× 过采样（esophagus + adrenal）

## 评估结果（验证集）

| 器官 | Dice | HD95 | NSD |
|------|------|------|-----|
| liver | 83.75% | 23.15 | 0.495 |
| spleen | 87.97% | 10.76 | 0.739 |
| left_kidney | 89.41% | 11.95 | 0.787 |
| right_kidney | 89.21% | 8.22 | 0.807 |
| stomach | 83.84% | 13.55 | 0.551 |
| gallbladder | 67.76% | 12.91 | 0.644 |
| **esophagus** | **0.83%** | 160.97 | 0.041 |
| pancreas | 65.38% | 20.33 | 0.464 |
| duodenum | 55.05% | 29.15 | 0.399 |
| colon | 74.95% | 32.79 | 0.581 |
| intestine | 76.62% | 18.42 | 0.526 |
| **adrenal** | **26.50%** | 46.71 | 0.165 |
| rectum | 67.77% | 9.21 | 0.427 |
| bladder | 86.07% | 8.62 | 0.647 |
| head_of_femur_L | 75.95% | 45.37 | 0.451 |
| head_of_femur_R | 76.20% | 37.31 | 0.528 |
| **Mean** | **69.20%** | **30.59** | **0.516** |

## 问题诊断

### 1. esophagus 崩溃（0.83% Dice）
- **现象**: 食管几乎未被分割，与 0318_0950（0.76%）类似
- **可能原因**:
  - ALP 在 32×32 下采样时，食管涂鸦（约 0.28% 像素）极易在降采样中丢失，导致传播结果为 0
  - 归一化后错误分配概率，反而抑制食管学习
  - 若已应用 `has_signal` 修复，需确认 ALP 的 `alp_size` 是否足够（当前 48）
- **建议**:
  - 增大 ALP 的 `alp_size`（如 64→96），减少下采样对食管骨架的破坏
  - 对 esophagus 单独提高过采样率（2→3 或 4）
  - 检查 `models/alp.py` 中 `has_signal` 逻辑是否生效

### 2. adrenal 偏低（26.50% Dice）
- **现象**: 肾上腺体积小、分布稀疏，弱监督下难以学习
- **建议**:
  - 提高 adrenal 过采样因子（3× 或 4×）
  - 考虑对 adrenal 类单独调高 `lambda_pseudo` 或 `pseudo_conf_low`
  - 检查 scribble 中 adrenal 标注覆盖是否充分

### 3. 其他观察
- 大器官（spleen/kidney/stomach/bladder）表现良好，Dice 83~89%
- Mean Dice 69.20%，与 0318_0950（69.35%）基本持平
- 训练在 epoch 56 达到最佳后 plateau，约 40 epoch 无提升后早停

## 目录结构
```
0318_1152_ua_mambaseg/
├── checkpoints/
│   ├── best_model.pth
│   └── final_model.pth
├── train_log.txt
├── ua_mambaseg_results.json
├── training_summary.md
├── visualizations/     # 30 张对比图
└── predictions/
    └── word_0001/      # 样本预测 NIfTI
```
