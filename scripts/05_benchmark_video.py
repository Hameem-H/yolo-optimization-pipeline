import sys, time, csv, argparse, statistics
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, project_path, ensure_results, sync_cuda

def main():
    import torch
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None, help="Video file path; defaults to config video_path")
    parser.add_argument("--model", default=None, help="Model path; defaults to first available Large checkpoint")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--half", action="store_true", help="Use FP16 for PyTorch .pt checkpoints")
    args = parser.parse_args()
    cfg = load_config()
    source = project_path(args.source or cfg["paths"]["video_path"])
    if args.model:
        model_path = project_path(args.model)
    else:
        model_path = project_path(cfg["models"]["large"]["checkpoint"])
    if not source.exists():
        raise FileNotFoundError(source)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model = YOLO(str(model_path), task="detect")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    imgsz = args.imgsz or cfg["inference"]["baseline_imgsz"]
    frame_count = 0
    read_ms, predict_ms = [], []
    wall_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        read_ms.append((time.perf_counter() - t0) * 1000)
        if not ok:
            break
        sync_cuda()
        t0 = time.perf_counter()
        _ = model.predict(frame, imgsz=imgsz, device=cfg["hardware"]["device"],
            half=(args.half and model_path.suffix == ".pt"), conf=cfg["inference"]["confidence"],
            iou=cfg["inference"]["iou"], max_det=cfg["inference"]["max_det"], verbose=False)
        sync_cuda()
        predict_ms.append((time.perf_counter() - t0) * 1000)
        frame_count += 1
        if args.max_frames and frame_count >= args.max_frames:
            break
    wall_seconds = time.perf_counter() - wall_start
    cap.release()
    out = ensure_results(cfg)
    row = {
        "source": str(source), "model": str(model_path), "imgsz": imgsz,
        "frames": frame_count, "wall_seconds": wall_seconds,
        "end_to_end_fps": frame_count / wall_seconds if wall_seconds else 0,
        "mean_read_ms": statistics.mean(read_ms[:-1] if len(read_ms) > frame_count else read_ms) if read_ms else 0,
        "mean_predict_call_ms": statistics.mean(predict_ms) if predict_ms else 0,
        "p50_predict_call_ms": float(np.percentile(predict_ms, 50)) if predict_ms else 0,
        "p95_predict_call_ms": float(np.percentile(predict_ms, 95)) if predict_ms else 0
    }
    print(row)
    path = out / "recorded_video_benchmark.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print("Saved:", path)

if __name__ == "__main__":
    main()
