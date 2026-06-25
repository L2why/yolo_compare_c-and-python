#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Detection {
    int class_id;
    float confidence;
    cv::Rect box;
};

struct LetterboxInfo {
    cv::Mat blob_image;
    float scale;
    int pad_x;
    int pad_y;
};

struct ModelConfig {
    std::string name;
    fs::path onnx_path;
};

static bool is_image(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

static LetterboxInfo letterbox(const cv::Mat& image, int target_size) {
    int width = image.cols;
    int height = image.rows;
    float scale = std::min(static_cast<float>(target_size) / width, static_cast<float>(target_size) / height);
    int new_w = static_cast<int>(std::round(width * scale));
    int new_h = static_cast<int>(std::round(height * scale));

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h));

    cv::Mat canvas(target_size, target_size, image.type(), cv::Scalar(114, 114, 114));
    int pad_x = (target_size - new_w) / 2;
    int pad_y = (target_size - new_h) / 2;
    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h)));
    return {canvas, scale, pad_x, pad_y};
}

static std::vector<Detection> postprocess(
    const cv::Mat& output,
    const cv::Size& original_size,
    const LetterboxInfo& info,
    float conf_threshold,
    float nms_threshold) {
    cv::Mat out = output;
    if (out.dims == 3) {
        // YOLOv8 export shape is usually [1, 5, 8400] for one class.
        out = cv::Mat(out.size[1], out.size[2], CV_32F, out.ptr<float>());
        cv::transpose(out, out);
    } else if (out.rows < out.cols) {
        cv::transpose(out, out);
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int i = 0; i < out.rows; ++i) {
        const float* row = out.ptr<float>(i);
        float cx = row[0];
        float cy = row[1];
        float w = row[2];
        float h = row[3];

        int class_id = 0;
        float score = row[4];
        if (out.cols > 5) {
            score = row[4];
            for (int c = 5; c < out.cols; ++c) {
                if (row[c] > score) {
                    score = row[c];
                    class_id = c - 4;
                }
            }
        }

        if (score < conf_threshold) {
            continue;
        }

        float x1 = (cx - w / 2.0f - info.pad_x) / info.scale;
        float y1 = (cy - h / 2.0f - info.pad_y) / info.scale;
        float x2 = (cx + w / 2.0f - info.pad_x) / info.scale;
        float y2 = (cy + h / 2.0f - info.pad_y) / info.scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(original_size.width - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(original_size.height - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(original_size.width - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(original_size.height - 1));

        boxes.emplace_back(cv::Point(static_cast<int>(x1), static_cast<int>(y1)), cv::Point(static_cast<int>(x2), static_cast<int>(y2)));
        scores.push_back(score);
        class_ids.push_back(class_id);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold, nms_threshold, keep);

    std::vector<Detection> detections;
    for (int idx : keep) {
        detections.push_back({class_ids[idx], scores[idx], boxes[idx]});
    }
    return detections;
}

static void draw_detections(cv::Mat& image, const std::vector<Detection>& detections) {
    for (const auto& det : detections) {
        cv::rectangle(image, det.box, cv::Scalar(0, 0, 255), 2);
        std::ostringstream label;
        label << "H " << std::fixed << std::setprecision(2) << det.confidence;
        cv::putText(image, label.str(), det.box.tl() + cv::Point(0, -4), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
    }
}

int main(int argc, char** argv) {
    fs::path image_dir = "dataset/images/val";
    fs::path output_csv = "results/tables/cpp_inference_benchmark.csv";
    fs::path output_dir = "results/images/cpp_infer";
    int imgsz = 640;
    int repeats = 5;
    int warmup_images = 2;
    float conf = 0.25f;
    float iou = 0.45f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& name) {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + name);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--image-dir") image_dir = require_value(arg);
        else if (arg == "--csv") output_csv = require_value(arg);
        else if (arg == "--output-dir") output_dir = require_value(arg);
        else if (arg == "--imgsz") imgsz = std::stoi(require_value(arg));
        else if (arg == "--repeats") repeats = std::stoi(require_value(arg));
        else if (arg == "--warmup-images") warmup_images = std::stoi(require_value(arg));
        else if (arg == "--conf") conf = std::stof(require_value(arg));
        else if (arg == "--iou") iou = std::stof(require_value(arg));
    }

    std::vector<ModelConfig> models = {
        {"yolov8n_baseline", "models/yolov8n_baseline_best.onnx"},
        {"yolov8n_tuned_e50", "models/yolov8n_tuned_e50_best.onnx"},
        {"yolov8s_baseline", "models/yolov8s_baseline_best.onnx"},
    };

    std::vector<fs::path> images;
    for (const auto& entry : fs::directory_iterator(image_dir)) {
        if (entry.is_regular_file() && is_image(entry.path())) {
            images.push_back(entry.path());
        }
    }
    std::sort(images.begin(), images.end());
    if (images.empty()) {
        std::cerr << "No images found in " << image_dir << "\n";
        return 1;
    }

    fs::create_directories(output_csv.parent_path());
    fs::create_directories(output_dir);
    std::ofstream csv(output_csv);
    csv << "model,model_path,images,repeats,imgsz,conf,iou,avg_ms,fps,min_ms,max_ms,total_detections,avg_detections_per_image\n";

    for (const auto& model_cfg : models) {
        if (!fs::exists(model_cfg.onnx_path)) {
            std::cerr << "skip missing model: " << model_cfg.onnx_path << "\n";
            continue;
        }
        std::cout << "benchmark " << model_cfg.name << ": " << model_cfg.onnx_path << "\n";
        cv::dnn::Net net = cv::dnn::readNetFromONNX(model_cfg.onnx_path.string());
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

        for (int i = 0; i < std::min<int>(warmup_images, images.size()); ++i) {
            cv::Mat image = cv::imread(images[i].string());
            auto prep = letterbox(image, imgsz);
            cv::Mat blob = cv::dnn::blobFromImage(prep.blob_image, 1.0 / 255.0, cv::Size(imgsz, imgsz), cv::Scalar(), true, false);
            net.setInput(blob);
            cv::Mat output = net.forward();
            (void)output;
        }

        std::vector<double> elapsed;
        int total_detections = 0;
        bool saved = false;
        fs::path model_output_dir = output_dir / model_cfg.name;
        fs::create_directories(model_output_dir);

        for (int r = 0; r < repeats; ++r) {
            for (const auto& image_path : images) {
                cv::Mat image = cv::imread(image_path.string());
                auto prep = letterbox(image, imgsz);
                cv::Mat blob = cv::dnn::blobFromImage(prep.blob_image, 1.0 / 255.0, cv::Size(imgsz, imgsz), cv::Scalar(), true, false);

                auto start = std::chrono::steady_clock::now();
                net.setInput(blob);
                cv::Mat output = net.forward();
                auto end = std::chrono::steady_clock::now();

                double ms = std::chrono::duration<double, std::milli>(end - start).count();
                elapsed.push_back(ms);
                auto detections = postprocess(output, image.size(), prep, conf, iou);
                total_detections += static_cast<int>(detections.size());

                if (!saved) {
                    cv::Mat annotated = image.clone();
                    draw_detections(annotated, detections);
                    cv::imwrite((model_output_dir / image_path.filename()).string(), annotated);
                }
            }
            saved = true;
        }

        double sum = std::accumulate(elapsed.begin(), elapsed.end(), 0.0);
        double avg = sum / elapsed.size();
        double min_ms = *std::min_element(elapsed.begin(), elapsed.end());
        double max_ms = *std::max_element(elapsed.begin(), elapsed.end());
        double fps = avg > 0 ? 1000.0 / avg : 0.0;
        double avg_det = total_detections / static_cast<double>(elapsed.size());

        csv << model_cfg.name << ","
            << model_cfg.onnx_path.string() << ","
            << images.size() << ","
            << repeats << ","
            << imgsz << ","
            << conf << ","
            << iou << ","
            << std::fixed << std::setprecision(3) << avg << ","
            << fps << ","
            << min_ms << ","
            << max_ms << ","
            << total_detections << ","
            << avg_det << "\n";
    }

    std::cout << "wrote " << output_csv << "\n";
    return 0;
}
