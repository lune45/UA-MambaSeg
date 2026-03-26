# 0323_1219_ua_mambaseg

本次输出目录（2025-03-23 12:19 命名），对应训练实验 `0321_1837_ua_mambaseg`（early stop epoch 94，best val Dice **0.6541**）。

## 内容

| 文件/目录 | 说明 |
|-----------|------|
| `train_log.txt` | 训练完整日志（从项目根复制） |
| `eval.log` | `evaluate.py` 终端输出 |
| `eval/ua_mambaseg_results.json` | WORD 验证集逐类指标（Dice/NSD/HD95/ASD） |
| `eval/visualizations/` | 30 张验证集可视化 PNG |
| `predict.log` | `predict.py` 终端输出 |
| `predict/prediction.nii.gz` | 对 `word_0001` 验证体积的推理结果 |
| `REPORT.md` | 测试摘要报告 |

## 命令（可复现）

```bash
# 评估（4103 slices）
python evaluate.py --config configs/word.yaml \
  --checkpoint experiments/word/0321_1837_ua_mambaseg/checkpoints/best_model.pth \
  --output_dir output/0323_1219_ua_mambaseg --save_vis --num_vis 30 --gpu 0

# 推理单例
python predict.py --config configs/word.yaml \
  --checkpoint experiments/word/0321_1837_ua_mambaseg/checkpoints/best_model.pth \
  --input data/WORD/imagesVal/word_0001.nii.gz \
  --output output/0323_1219_ua_mambaseg/predict
```

注：`*.nii.gz` 默认在 `.gitignore` 中，若需提交到 git 请 `git add -f` 或调整忽略规则。
