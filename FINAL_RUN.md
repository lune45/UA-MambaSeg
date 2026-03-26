# 毕设终版仓库说明（最后一轮训练）

本提交对齐 **2025-03 起** 的代码与实验整理，便于答辩与复现。

## 代码要点（相对早期版本）

- **双分支独立解码器**：`decoder_h` / `decoder_d`（`models/ua_mambaseg.py`）
- **ALP**：食道(7)、肾上腺(12) 使用模型预测通道，避免低分辨率 ALP 不可靠（`models/alp.py`）
- **损失**：`L_sup` + rampup×`L_pseudo` + `λ_consist`×`L_consist` + `0.05`×`L_diverse`（`losses/total_loss.py`）
- **预处理**：H5 体级 Z-score；在线去掉冗余 `Resize`（已为 256 则跳过）、去掉重复逐切片 `Normalize`（`data/augmentation.py`）
- **续训**：checkpoint 保存/恢复 `scheduler_state_dict`（`train.py`）
- **数据**：食道过采样 ×6、肾上腺-only ×4（`data/dataset.py`）

## 本仓库随附的产出（不含大权重）

| 路径 | 说明 |
|------|------|
| `train_log.txt` | 当前/最近一次训练日志（若训练未结束会持续更新） |
| `train_log_full.txt` | 续训实验日志快照 |
| `output/0323_1219_ua_mambaseg/` | 一次完整评估与预测输出（JSON、可视化、`REPORT.md`） |
| `debug_preprocess.png` | 预处理诊断对比图 |

**不提交**：`*.pth`、`experiments/`、`data/WORD/` 等见 `.gitignore`。权重请在本地或网盘单独备份。

## 训练与推送后说明

- 训练完成后可将 **最佳** `best_model.pth` 单独备份，勿强行塞进 Git。
- 评估：`python evaluate.py`；推理：`python predict.py`（见 `README.md`）。
