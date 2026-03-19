# 训练总结 — 0318_0950_ua_mambaseg

## 基本信息
- **模型**: UA-MambaSeg（双分支 Mamba + UEM + ALP）
- **数据集**: WORD（16器官腹部CT）
- **监督方式**: 涂鸦弱监督（Scribble）
- **参数量**: 27.14M | FLOPs: 42.42G | FPS: 24.9
- **训练时间**: 103 epoch（早停，patience=40）
- **最佳验证 Dice**: 0.6597（epoch 63）

## 配置
- batch_size: 8 + gradient_accumulation×2（等效 bs=16）
- lr: 1e-4（warmup 10 epoch，CosineAnnealing）
- encoder_channels: [64, 128, 256, 512]
- rampup_epochs: 100
- lambda_consist: 1.0 | consist_low/high: 0.2/0.8
- ALP: 32×32 降采样，3步传播，conf_cap=0.7
- 小器官 3× 过采样（esophagus + adrenal）

## 评估结果（验证集）

| 器官 | Dice | HD95 | NSD |
|------|------|------|-----|
| liver | 83.42% | 21.56 | 0.503 |
| spleen | 89.82% | 9.38 | 0.817 |
| left_kidney | 89.09% | 8.72 | 0.852 |
| right_kidney | 88.98% | 13.41 | 0.834 |
| stomach | 85.10% | 14.28 | 0.577 |
| gallbladder | 65.66% | 14.71 | 0.629 |
| **esophagus** | **0.76%** | 165.30 | 0.052 |
| pancreas | 70.12% | 20.10 | 0.504 |
| duodenum | 56.28% | 28.65 | 0.423 |
| colon | 75.39% | 32.74 | 0.592 |
| intestine | 77.79% | 18.70 | 0.560 |
| **adrenal** | **29.73%** | 42.96 | 0.187 |
| rectum | 66.77% | 9.55 | 0.396 |
| bladder | 84.56% | 8.28 | 0.544 |
| head_of_femur_L | 72.73% | 40.71 | 0.484 |
| head_of_femur_R | 73.39% | 45.50 | 0.526 |
| **Mean** | **69.35%** | **30.91** | **0.530** |

## 关键观察
- 大器官（spleen/kidney/stomach）表现良好，Dice 85~90%
- esophagus 几乎未分割（0.76%），adrenal 仍偏低（29.7%）
- Mean Dice 69.35%，较上一轮 0315_1955（69.76%）略降

## 目录结构
```
0318_0950_ua_mambaseg/
├── checkpoints/
│   ├── best_model.pth
│   └── final_model.pth
├── train_log.txt
├── ua_mambaseg_results.json
├── training_summary.md
├── visualizations/     # 30 张对比图
└── predictions/        # word_0100 预测 NIfTI
```
