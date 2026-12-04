import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT

def main():
    import platform
    print("Python:", platform.python_version())
    try:
        import torch
        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("PyTorch CUDA build:", torch.version.cuda)
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
            print("Total VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    except Exception as e:
        print("PyTorch check failed:", repr(e))
    try:
        import ultralytics
        print("Ultralytics:", ultralytics.__version__)
    except Exception as e:
        print("Ultralytics check failed:", repr(e))
    try:
        import onnxruntime as ort
        print("ONNX Runtime:", ort.__version__)
        print("ONNX providers:", ort.get_available_providers())
    except Exception as e:
        print("ONNX Runtime check failed:", repr(e))
    try:
        import tensorrt as trt
        print("TensorRT:", trt.__version__)
    except Exception as e:
        print("TensorRT Python bindings unavailable:", repr(e))
    print("\\nProject root:", ROOT)

if __name__ == "__main__":
    main()
