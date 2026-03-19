# 训练总结 — 0315_1955_ua_mambaseg

## 基本信息
- **模型**: UA-MambaSeg（双分支 Mamba + UEM + ALP）
- **数据集**: WORD（16器官腹部CT）
- **监督方式**: 涂鸦弱监督（Scribble）
- **参数量**: 27.14M | FLOPs: 42.42G | FPS: 22.7
- **训练时间**: 75 epoch（早停，patience=40）
- **最佳验证 Dice**: 0.6761（epoch 35）

## 配置
- batch_size: 8 + gradient_accumulation×2（等效 bs=16）
- lr: 1e-4（warmup 10 epoch，CosineAnnealing）
- encoder_channels: [64, 128, 256, 512]
- rampup_epochs: 100
- lambda_consist: 1.0 | consist_low/high: 0.2/0.8
- confidence_threshold: 0.65

## 评估结果（验证集）

| 器官 | Dice | HD95 | NSD |
|------|------|------|-----|
| liver | 84.21% | 36.00 | 0.455 |
| spleen | 78.80% | 19.29 | 0.375 |
| left_kidney | 85.77% | 12.73 | 0.616 |
| right_kidney | 82.74% | 11.33 | 0.533 |
| stomach | 86.35% | 13.97 | 0.608 |
| gallbladder | 63.59% | 12.56 | 0.599 |
| **esophagus** | **36.53%** | 23.50 | 0.259 |
| pancreas | 67.52% | 21.91 | 0.503 |
| duodenum | 56.74% | 27.38 | 0.427 |
| colon | 73.46% | 31.18 | 0.495 |
| intestine | 75.52% | 20.29 | 0.467 |
| **adrenal** | **38.26%** | 39.92 | 0.337 |
| rectum | 64.72% | 9.03 | 0.464 |
| bladder | 85.56% | 8.32 | 0.606 |
| head_of_femur_L | 65.07% | 58.25 | 0.464 |
| head_of_femur_R | 71.28% | 78.42 | 0.462 |
| **Mean** | **69.76%** | **26.51** | **0.479** |

## 关键观察
- 大器官（liver/stomach/kidney）表现良好，Dice 82~86%
- 小器官（esophagus 36.5%、adrenal 38.3%）仍是瓶颈
- ALP refined-vs-model Dice 在 E30~E70 维持在 0.90~0.95，说明 ALP 对模型预测依赖过强
- conf_mask_ratio 持续下降（E1: 0.018 → E75: 0.028），一致性损失有效区域过小

## 下一轮改进（已就绪）
1. **ALP 3步传播 + conf_cap=0.7**：强制传播标签贡献≥30%
2. **类别加权损失**：esophagus×5、adrenal×4、gallbladder×3 等
3. **小器官3×过采样**：esophagus/adrenal 切片重复出现
4. **伪标签质量过滤**：conf<0.6 不参与 L_pseudo
