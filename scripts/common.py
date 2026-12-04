from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config(config_path=None):
    path = Path(config_path) if config_path else ROOT / "configs" / "pipeline.yaml"
    if not path.is_absolute():
        path = ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def project_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p

def ensure_results(cfg):
    p = project_path(cfg["paths"]["results_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p

def available_artifacts(cfg):
    found = []
    for variant, item in cfg["models"].items():
        ckpt = project_path(item["checkpoint"])
        candidates = [
            ("PyTorch_FP32", ckpt),
            ("PyTorch_FP16", ckpt),
            ("ONNX", ckpt.with_suffix(".onnx")),
        ]
        for resolution in cfg["inference"]["resolutions"]:
            engine = ckpt.with_suffix(".engine") if resolution == cfg["export"]["imgsz"] else ckpt.with_name(f"best_{resolution}.engine")
            candidates.append((f"TensorRT_FP16_{resolution}", engine))
        candidates.append(("TensorRT_INT8", ckpt.with_name("best_engine_int8.engine")))
        for fmt, candidate in candidates:
            if candidate.exists():
                found.append((variant, fmt, candidate))
    return found

def sync_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
