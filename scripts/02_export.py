import sys, shutil, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, project_path

def copy_export(exported, target):
    if exported is None:
        raise RuntimeError("Ultralytics export did not return an artifact path.")
    source = Path(str(exported))
    if not source.exists():
        raise FileNotFoundError(f"Export output not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    print("Saved:", target)

def main():
    from ultralytics import YOLO
    cfg = load_config()
    ex = cfg["export"]
    for variant, model_cfg in cfg["models"].items():
        checkpoint = project_path(model_cfg["checkpoint"])
        if not checkpoint.exists():
            print(f"[SKIP] {variant}: checkpoint missing: {checkpoint}")
            continue
        print(f"\\n===== EXPORT {variant.upper()} =====")
        model = YOLO(str(checkpoint))
        out_dir = checkpoint.parent
        tasks = [
            ("onnx", {"format": "onnx", "imgsz": ex["imgsz"], "batch": ex["batch"],
                      "dynamic": ex["dynamic"], "simplify": ex["simplify"], "device": cfg["hardware"]["device"]},
             out_dir / "best.onnx"),
        ]
        # Static TensorRT engines are shape-specific. Build one per requested resolution.
        for resolution in cfg["inference"]["resolutions"]:
            tasks.append((f"engine_{resolution}", {
                "format": "engine", "imgsz": resolution, "batch": ex["batch"],
                "dynamic": False, "half": True, "workspace": ex["workspace_gb"],
                "device": cfg["hardware"]["device"]
            }, out_dir / ("best.engine" if resolution == ex["imgsz"] else f"best_{resolution}.engine")))
        if ex.get("int8", False):
            data_yaml = project_path(cfg["paths"]["dataset_yaml"])
            if not data_yaml.exists():
                print(f"[SKIP INT8] Dataset YAML missing: {data_yaml}")
            else:
                tasks.append(("engine_int8", {"format": "engine", "imgsz": ex["imgsz"],
                    "batch": ex["batch"], "dynamic": False, "int8": True,
                    "data": str(data_yaml), "fraction": ex["int8_calibration_fraction"],
                    "workspace": ex["workspace_gb"], "device": cfg["hardware"]["device"]},
                    out_dir / "best_engine_int8.engine"))
        for name, kwargs, target in tasks:
            print(f"\\nExporting {name}: {kwargs}")
            try:
                exported = model.export(**kwargs)
                copy_export(exported, target)
            except Exception as e:
                print(f"[FAILED] {variant} {name}: {e}")
                traceback.print_exc()
    print("\\nExport process finished. Review all logs before benchmarking.")

if __name__ == "__main__":
    main()
