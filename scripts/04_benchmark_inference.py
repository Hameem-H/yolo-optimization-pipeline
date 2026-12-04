import sys, time, csv, argparse, statistics, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, project_path, ensure_results, available_artifacts, sync_cuda

def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")

def main():
    import torch
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = ensure_results(cfg)
    device = cfg["hardware"]["device"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark.")
    # One deterministic representative frame; source is in-memory, so video decode is excluded.
    h = w = 1280
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    rows = []
    for variant, fmt, artifact in available_artifacts(cfg):
        for imgsz in cfg["inference"]["resolutions"]:
            for batch in cfg["inference"]["batch_sizes"]:
                if fmt.startswith("TensorRT_FP16_") and imgsz != int(fmt.rsplit("_", 1)[1]):
                    continue
                if fmt == "TensorRT_INT8" and imgsz != cfg["export"]["imgsz"]:
                    continue
                print(f"\\n{variant} | {fmt} | imgsz={imgsz} | batch={batch}")
                try:
                    model = YOLO(str(artifact), task="detect")
                    images = [frame.copy() for _ in range(batch)]
                    half = fmt == "PyTorch_FP16"
                    for _ in range(cfg["inference"]["warmup_iterations"]):
                        _ = model.predict(images, imgsz=imgsz, device=device, half=half,
                            conf=cfg["inference"]["confidence"], iou=cfg["inference"]["iou"],
                            max_det=cfg["inference"]["max_det"], verbose=False)
                    sync_cuda()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    call_ms, infer_ms = [], []
                    for _ in range(cfg["inference"]["repeats"]):
                        for _ in range(cfg["inference"]["measured_iterations"]):
                            sync_cuda()
                            start = time.perf_counter()
                            result = model.predict(images, imgsz=imgsz, device=device, half=half,
                                conf=cfg["inference"]["confidence"], iou=cfg["inference"]["iou"],
                                max_det=cfg["inference"]["max_det"], verbose=False)
                            sync_cuda()
                            call_ms.append((time.perf_counter() - start) * 1000)
                            try:
                                infer_ms.append(float(result[0].speed["inference"]))
                            except Exception:
                                pass
                    total_images = len(call_ms) * batch
                    total_seconds = sum(call_ms) / 1000
                    allocated = torch.cuda.max_memory_allocated(device) / 1024**2
                    reserved = torch.cuda.max_memory_reserved(device) / 1024**2
                    row = {
                        "variant": variant, "artifact": fmt, "model_path": str(artifact),
                        "imgsz": imgsz, "batch": batch, "repeats": cfg["inference"]["repeats"],
                        "calls": len(call_ms),
                        "throughput_fps": total_images / total_seconds if total_seconds else 0,
                        "call_latency_p50_ms": percentile(call_ms, 50),
                        "call_latency_p95_ms": percentile(call_ms, 95),
                        "per_frame_amortized_p50_ms": percentile(call_ms, 50) / batch,
                        "mean_model_inference_ms": statistics.mean(infer_ms) if infer_ms else "",
                        "peak_torch_allocated_mb": allocated,
                        "peak_torch_reserved_mb": reserved
                    }
                    rows.append(row)
                    print(row)
                    del model
                    torch.cuda.empty_cache()
                except Exception as e:
                    print("[FAILED]", repr(e))
                    traceback.print_exc()
    if rows:
        path = out / "inference_benchmark.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("\\nSaved:", path)

if __name__ == "__main__":
    main()
