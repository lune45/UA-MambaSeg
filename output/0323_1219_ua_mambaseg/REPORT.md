# 测试报告 · 0323_1219_ua_mambaseg

## 1. 训练摘要（来源：`train_log.txt`）

| 项目 | 值 |
|------|-----|
| 实验目录 | `experiments/word/0321_1837_ua_mambaseg/` |
| 训练轮数 | 94 / 200（Early stopping，patience=60） |
| **Best val Dice** | **0.6541** |
| 参数量 | 27.14M |

## 2. 验证集评估（`evaluate.py`）

- **数据**：WORD val，4103 slices（lazy H5）
- **模型**：ua_mambaseg，`best_model.pth`
- **速度**：FLOPs ≈ 42.42G，FPS ≈ 31.9（脚本内测）

### 逐类 Dice（%）

| 器官 | Dice | NSD | HD95 | ASD |
|------|------|-----|------|-----|
| liver | 81.5 | 46.9 | 25.25 | 8.49 |
| spleen | 85.4 | 65.5 | 17.74 | 6.37 |
| left_kidney | 91.0 | 87.8 | 9.90 | 3.47 |
| right_kidney | 90.2 | 85.5 | 5.72 | 1.68 |
| stomach | 82.5 | 52.1 | 16.84 | 5.28 |
| gallbladder | 60.3 | 55.8 | 18.19 | 6.85 |
| **esophagus** | **11.8** | 6.3 | 123.70 | 92.86 |
| pancreas | 64.5 | 47.5 | 28.16 | 9.39 |
| duodenum | 54.0 | 39.2 | 28.75 | 9.99 |
| colon | 73.9 | 59.1 | 37.11 | 11.57 |
| intestine | 75.2 | 56.6 | 19.32 | 5.37 |
| **adrenal** | **1.4** | 4.9 | 165.04 | 96.94 |
| rectum | 71.9 | 55.8 | 8.65 | 3.62 |
| bladder | 80.7 | 39.5 | 11.86 | 4.79 |
| head_of_femur_L | 77.7 | 59.0 | 92.14 | 35.80 |
| head_of_femur_R | 71.0 | 59.4 | 28.23 | 11.90 |
| **Mean** | **67.1** | 51.3 | 39.79 | 19.65 |

**说明**：食道、肾上腺 Dice 仍明显偏低，与体积小、涂鸦稀疏及指标难度相关；大器官（肝脾肾等）表现稳定。

## 3. 单例推理（`predict.py`）

| 项目 | 值 |
|------|-----|
| 输入 | `data/WORD/imagesVal/word_0001.nii.gz` |
| 输出 | `predict/prediction.nii.gz` |
| 状态 | 成功保存，无运行时错误 |

（PyTorch `torch.load` 的 FutureWarning 可忽略或后续加 `weights_only=True`。）

## 4. 产出文件

- `eval/ua_mambaseg_results.json`：完整 JSON 指标
- `eval/visualizations/`：30 张 PNG
- `eval.log` / `predict.log`：完整控制台日志

---

*自动生成于评估与预测脚本跑通后。*
