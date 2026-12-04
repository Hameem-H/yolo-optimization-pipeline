import sys, csv, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, project_path, ensure_results

def main():
    from ultralytics import YOLO
    cfg = load_config()
    data = project_path(cfg["paths"]["dataset_yaml"])
    if not data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")
    out = ensure_results(cfg)
    rows, class_rows = [], []
    for variant, model_cfg in cfg["models"].items():
        ckpt = project_path(model_cfg["checkpoint"])
        candidates = [
            ("PyTorch_FP32", ckpt),
            ("ONNX", ckpt.with_suffix(".onnx")),
        ]
        for resolution in cfg["inference"]["resolutions"]:
            engine = ckpt.with_suffix(".engine") if resolution == cfg["export"]["imgsz"] else ckpt.with_name(f"best_{resolution}.engine")
            candidates.append((f"TensorRT_FP16_{resolution}", engine))
        candidates.append(("TensorRT_INT8", ckpt.with_name("best_engine_int8.engine")))
        for label, artifact in candidates:
            if not artifact.exists():
                continue
            print(f"\\n===== VALIDATE {variant} / {label}: {artifact} =====")
            try:
                model = YOLO(str(artifact), task="detect")
                metrics = model.val(
                    data=str(data),
                    imgsz=(int(label.rsplit("_", 1)[1]) if label.startswith("TensorRT_FP16_") else cfg["validation"]["imgsz"]),
                    batch=cfg["validation"]["batch"],
                    device=cfg["hardware"]["device"],
                    workers=cfg["validation"]["workers"],
                    plots=cfg["validation"]["plots"],
                    verbose=False
                )
                box = metrics.box
                row = {
                    "variant": variant, "artifact": label, "path": str(artifact),
                    "imgsz": (int(label.rsplit("_", 1)[1]) if label.startswith("TensorRT_FP16_") else cfg["validation"]["imgsz"]),
                    "precision": float(box.mp), "recall": float(box.mr),
                    "map50": float(box.map50), "map50_95": float(box.map)
                }
                rows.append(row)
                print(row)
                try:
                    names = model.names
                    maps = box.maps
                    for class_id, ap in enumerate(maps):
                        class_rows.append({
                            "variant": variant, "artifact": label, "class_id": class_id,
                            "class_name": names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id),
                            "map50_95": float(ap)
                        })
                except Exception as e:
                    print("Per-class metrics unavailable:", e)
            except Exception as e:
                print(f"[FAILED] {label}: {e}")
                traceback.print_exc()
    for filename, data_rows in [
        ("validation_results.csv", rows),
        ("per_class_validation.csv", class_rows)
    ]:
        if data_rows:
            with (out / filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data_rows[0].keys()))
                writer.writeheader()
                writer.writerows(data_rows)
    print("\\nSaved validation results to", out)

if __name__ == "__main__":
    main()
