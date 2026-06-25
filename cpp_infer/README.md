# C++ OpenCV DNN Inference

This folder contains a C++ benchmark for YOLOv8 ONNX models exported from the project.

## Files

- `yolo_dnn_benchmark.cpp`: loads ONNX models with OpenCV DNN, runs validation images, applies NMS, saves annotated images, and writes a CSV benchmark.
- `CMakeLists.txt`: CMake build file.

## Required Local Tools

The current machine has `g++`, but still needs:

- CMake
- OpenCV C++ development package with the `dnn` module

The Python package `opencv-python` is not enough for C++ compilation because it does not provide the normal C++ headers and import libraries.

## Build Example

If OpenCV is installed and `OpenCV_DIR` points to the directory containing `OpenCVConfig.cmake`, run:

```powershell
cmake -S cpp_infer -B cpp_infer/build -DOpenCV_DIR="C:/path/to/opencv/build"
cmake --build cpp_infer/build --config Release
```

If using MinGW and manually installed OpenCV, the exact `OpenCV_DIR` depends on your OpenCV build.

## Run Example

```powershell
.\cpp_infer\build\Release\yolo_dnn_benchmark.exe --image-dir dataset/images/val --repeats 5
```

Expected output:

```text
results/tables/cpp_inference_benchmark.csv
results/images/cpp_infer/
```
