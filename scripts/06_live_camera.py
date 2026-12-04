import sys, time, argparse, threading
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, project_path

class LatestFrameCapture:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera/source: {source}")
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.frames_read = 0
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.frames_read += 1

    def read_latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()

def main():
    import torch
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None, help="Camera index or video/stream path")
    parser.add_argument("--model", default=None, help="Path to .pt, .onnx or .engine")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--half", action="store_true", help="Use FP16 for PyTorch .pt checkpoints")
    args = parser.parse_args()
    cfg = load_config()
    source = args.source if args.source is not None else cfg["camera"]["index"]
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    model_path = project_path(args.model or cfg["models"]["large"]["checkpoint"])
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model = YOLO(str(model_path), task="detect")
    capture = LatestFrameCapture(source)
    imgsz = args.imgsz or cfg["inference"]["baseline_imgsz"]
    window = cfg["camera"]["window_name"]
    infer_times = []
    displayed = 0
    start = time.perf_counter()
    try:
        while True:
            frame = capture.read_latest()
            if frame is None:
                continue
            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=imgsz, device=cfg["hardware"]["device"],
                half=(args.half and model_path.suffix == ".pt"), conf=cfg["inference"]["confidence"],
                iou=cfg["inference"]["iou"], max_det=cfg["inference"]["max_det"], verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000
            infer_times.append(infer_ms)
            displayed += 1
            annotated = result[0].plot()
            elapsed = max(time.perf_counter() - start, 1e-6)
            fps = displayed / elapsed
            cv2.putText(annotated, f"Loop FPS: {fps:.1f} | Predict: {infer_ms:.1f} ms",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if infer_times:
        import numpy as np
        print(f"Processed display iterations: {displayed}")
        print(f"Average predict-call latency: {np.mean(infer_times):.2f} ms")
        print(f"p95 predict-call latency: {np.percentile(infer_times, 95):.2f} ms")

if __name__ == "__main__":
    main()
