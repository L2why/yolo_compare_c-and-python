import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / "Ultralytics"))

from ultralytics import YOLO


DEFAULT_MODELS = [
    ("yolov8n_baseline", "runs/detect/runs/yolov8n_baseline/weights/best.pt"),
    ("yolov8n_tuned_e50", "runs/detect/runs/yolov8n_tuned_e50/weights/best.pt"),
    ("yolov8s_baseline", "runs/detect/runs/yolov8s_baseline/weights/best.pt"),
]


def image_files(image_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)


def benchmark_model(name, model_path, images, args, output_dir):
    model = YOLO(str(model_path))

    for img in images[: args.warmup_images]:
        model.predict(
            source=str(img),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )

    elapsed = []
    total_boxes = 0
    saved = False
    model_output_dir = output_dir / name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(args.repeats):
        for img in images:
            start = time.perf_counter()
            results = model.predict(
                source=str(img),
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            elapsed.append((time.perf_counter() - start) * 1000.0)
            total_boxes += len(results[0].boxes)

            if args.save_images and not saved:
                for result in results:
                    result.save(filename=str(model_output_dir / Path(result.path).name))
                saved = True

    avg_ms = sum(elapsed) / len(elapsed)
    return {
        "model": name,
        "model_path": str(model_path),
        "images": len(images),
        "repeats": args.repeats,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "avg_ms": avg_ms,
        "fps": 1000.0 / avg_ms if avg_ms > 0 else 0.0,
        "min_ms": min(elapsed),
        "max_ms": max(elapsed),
        "total_detections": total_boxes,
        "avg_detections_per_image": total_boxes / len(elapsed),
    }


def write_outputs(rows, csv_path, md_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "model_path",
        "images",
        "repeats",
        "imgsz",
        "conf",
        "iou",
        "avg_ms",
        "fps",
        "min_ms",
        "max_ms",
        "total_detections",
        "avg_detections_per_image",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Python Inference Benchmark\n\n")
        f.write("| Model | Images | Repeats | Avg ms/img | FPS | Min ms | Max ms | Total detections | Avg detections/img |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| `{row['model']}` | {row['images']} | {row['repeats']} | "
                f"{row['avg_ms']:.3f} | {row['fps']:.2f} | {row['min_ms']:.3f} | "
                f"{row['max_ms']:.3f} | {row['total_detections']} | "
                f"{row['avg_detections_per_image']:.2f} |\n"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", default="dataset/images/val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-images", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--csv", default="results/tables/python_inference_benchmark.csv")
    parser.add_argument("--md", default="results/tables/python_inference_benchmark.md")
    parser.add_argument("--output-dir", default="results/images/python_infer")
    args = parser.parse_args()

    images = image_files(Path(args.image_dir))
    if not images:
        raise SystemExit(f"No images found in {args.image_dir}")

    rows = []
    for name, model_path in DEFAULT_MODELS:
        path = Path(model_path)
        if not path.exists():
            print(f"skip missing model: {path}")
            continue
        print(f"benchmark {name}: {path}")
        rows.append(benchmark_model(name, path, images, args, Path(args.output_dir)))

    write_outputs(rows, Path(args.csv), Path(args.md))
    print(f"wrote {args.csv}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
