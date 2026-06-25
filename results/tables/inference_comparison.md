# Python vs C++ Inference Benchmark

All benchmarks use the validation set with 9 images, 5 repeats, image size 640, confidence threshold 0.25, and IoU threshold 0.45.

| Model | Python avg ms/img | Python FPS | Python detections | C++ avg ms/img | C++ FPS | C++ detections | C++ vs Python speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n_baseline` | 68.945 | 14.50 | 30 | 95.735 | 10.446 | 30 | 0.720x |
| `yolov8n_tuned_e50` | 107.484 | 9.30 | 30 | 102.748 | 9.733 | 25 | 1.046x |
| `yolov8s_baseline` | 333.398 | 3.00 | 35 | 231.553 | 4.319 | 30 | 1.440x |

## Summary

- `yolov8n_baseline` is fastest in Python, with 68.945 ms/img and 14.50 FPS.
- `yolov8n_baseline` is also fastest in C++, with 95.735 ms/img and 10.446 FPS.
- `yolov8s_baseline` is the slowest model, but C++ OpenCV DNN is faster than Python for this model.
- Detection counts differ slightly between Python `.pt` inference and C++ ONNX inference, especially for `yolov8n_tuned_e50` and `yolov8s_baseline`. This is normal enough to record, because the backends and postprocessing paths are not identical.

## Source Files

| Result | Path |
|---|---|
| Python benchmark | `results/tables/python_inference_benchmark.csv` |
| C++ benchmark | `results/tables/cpp_inference_benchmark.csv` |
| Combined benchmark | `results/tables/inference_comparison.csv` |
