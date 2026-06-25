# YOLOv8 标靶 H 检测实验项目

本项目用于完成基于 YOLOv8 的目标检测实验：在图像中检测标靶字母 `H`，并对比不同模型、不同训练参数以及 Python 与 C++ OpenCV DNN 的推理耗时。

## 项目目标

本项目主要完成以下内容：

- 整理 YOLO 格式数据集
- 使用 YOLOv8n 和 YOLOv8s 进行训练对比
- 对 YOLOv8n 进行调参前后对比
- 将训练后的 `.pt` 权重导出为 `.onnx`
- 使用 Python 进行推理测速
- 使用 C++ OpenCV DNN 加载 ONNX 模型进行推理测速
- 汇总训练指标和 Python/C++ 推理耗时结果

## 目录结构

```text
yolo_compare/
  dataset/                 数据集目录
    images/
      train/               训练集图片
      val/                 验证集图片
    labels/
      train/               训练集 YOLO 标注
      val/                 验证集 YOLO 标注
    data.yaml              YOLO 数据集配置文件

  models/                  原始模型和导出的 ONNX 模型
  runs/                    YOLO 训练输出目录
  python_infer/            Python 推理测速脚本
  cpp_infer/               C++ OpenCV DNN 推理测速程序
  results/
    tables/                训练和推理结果表格
    images/                推理或标注可视化图片
```

## 数据集说明

数据集配置文件为：

```text
dataset/data.yaml
```

当前类别只有一个：

```yaml
names:
  0: H
```

也就是说，模型只学习检测图像中的字母 `H`。标注格式为 YOLO 标准格式：

```text
class_id x_center y_center width height
```

其中坐标均为相对于图片宽高归一化后的比例值，范围为 `0` 到 `1`。

## 已训练模型

本项目已经完成 3 组训练：

| Run | Model | Epochs | 说明 |
|---|---|---:|---|
| `yolov8n_baseline` | `yolov8n.pt` | 30 | YOLOv8n 基线模型 |
| `yolov8n_tuned_e50` | `yolov8n.pt` | 50 | YOLOv8n 调参模型 |
| `yolov8s_baseline` | `yolov8s.pt` | 30 | YOLOv8s 基线模型 |

训练结果汇总见：

```text
results/tables/training_comparison.md
```

## ONNX 模型

已导出的 ONNX 模型位于：

```text
models/yolov8n_baseline_best.onnx
models/yolov8n_tuned_e50_best.onnx
models/yolov8s_baseline_best.onnx
```

这些模型用于 C++ OpenCV DNN 推理。

## Python 推理测速

Python 推理测速脚本位于：

```text
python_infer/benchmark_python.py
```

运行方式：

```bash
python python_infer/benchmark_python.py
```

输出结果：

```text
results/tables/python_inference_benchmark.csv
results/tables/python_inference_benchmark.md
results/images/python_infer/
```

## C++ OpenCV DNN 推理测速

C++ 推理程序位于：

```text
cpp_infer/yolo_dnn_benchmark.cpp
```

在 MSYS2 UCRT64 中编译：

```bash
cd /e/project/yolo_compare
cmake -S cpp_infer -B cpp_infer/build -G "MinGW Makefiles"
cmake --build cpp_infer/build
```

运行 C++ 推理测速：

```bash
./cpp_infer/build/yolo_dnn_benchmark.exe --image-dir dataset/images/val --repeats 5
```

输出结果：

```text
results/tables/cpp_inference_benchmark.csv
results/images/cpp_infer/
```

## 推理测速对比

Python 与 C++ 的最终推理耗时对比见：

```text
results/tables/inference_comparison.md
results/tables/inference_comparison.csv
```

当前主要结果如下：

| Model | Python avg ms/img | Python FPS | C++ avg ms/img | C++ FPS |
|---|---:|---:|---:|---:|
| `yolov8n_baseline` | 68.945 | 14.50 | 95.735 | 10.446 |
| `yolov8n_tuned_e50` | 107.484 | 9.30 | 102.748 | 9.733 |
| `yolov8s_baseline` | 333.398 | 3.00 | 231.553 | 4.319 |

## 实验结论

从训练指标看，`yolov8n_tuned_e50` 相比 `yolov8n_baseline` 明显提升了召回率和 mAP，说明增加训练轮数后模型在当前小数据集上学习得更充分。

从推理速度看，`yolov8n_baseline` 整体速度最快，适合对实时性要求更高的场景；`yolov8s_baseline` 模型更大，推理速度较慢，但在 C++ OpenCV DNN 中相比 Python 推理有明显加速。

需要注意的是，本项目数据集规模较小，验证集图片数量有限，因此 Precision、Recall、mAP 等指标只能作为本次实验对比依据，不能代表模型在大规模真实场景中的泛化性能。

## 关键结果文件

| 文件 | 作用 |
|---|---|
| `results/tables/training_comparison.md` | 训练结果对比 |
| `results/tables/python_inference_benchmark.md` | Python 推理测速 |
| `results/tables/cpp_inference_benchmark.csv` | C++ 推理测速 |
| `results/tables/inference_comparison.md` | Python/C++ 推理耗时对比 |
| `results/tables/inference_status.md` | 推理阶段完成状态 |

