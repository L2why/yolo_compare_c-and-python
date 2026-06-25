# YOLOv8 Training Comparison

Dataset: `dataset/data.yaml`

| Run | Model | Epochs | Image Size | Batch | Time (s) | Precision | Recall | mAP50 | mAP50-95 | Train Box Loss | Train Cls Loss | Train DFL Loss | Best PT | ONNX |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Baseline | `yolov8n.pt` | 30 | 640 | 4 | 238.218 | 0.98773 | 0.55556 | 0.64040 | 0.43660 | 0.85719 | 1.94569 | 1.03486 | `runs/detect/runs/yolov8n_baseline/weights/best.pt` | `models/yolov8n_baseline_best.onnx` |
| Tuned | `yolov8n.pt` | 50 | 640 | 4 | 384.501 | 1.00000 | 0.81631 | 0.92036 | 0.66304 | 0.82075 | 1.56116 | 0.98632 | `runs/detect/runs/yolov8n_tuned_e50/weights/best.pt` | `models/yolov8n_tuned_e50_best.onnx` |
| YOLOv8s baseline | `yolov8s.pt` | 30 | 640 | 4 | 358.834 | 0.84603 | 0.77778 | 0.84283 | 0.57262 | 0.86561 | 0.82942 | 1.04553 | `runs/detect/runs/yolov8s_baseline/weights/best.pt` | `models/yolov8s_baseline_best.onnx` |

The tuned `yolov8n` run improves recall and mAP substantially on the validation set, at the cost of longer training time.

The final validation pass for `yolov8s_baseline` reported Precision `0.872`, Recall `0.889`, mAP50 `0.879`, and mAP50-95 `0.607`. The table keeps the last row from `results.csv` for consistent comparison across runs.
