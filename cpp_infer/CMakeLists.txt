cmake_minimum_required(VERSION 3.16)
project(yolo_compare_cpp_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

add_executable(yolo_dnn_benchmark yolo_dnn_benchmark.cpp)
target_link_libraries(yolo_dnn_benchmark PRIVATE ${OpenCV_LIBS})

