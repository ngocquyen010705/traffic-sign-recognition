"""Đo FPS xử lý của từng cấu hình trên cùng đoạn video, chạy LẦN LƯỢT (không song song) -> results/tables/video_fps.csv

FPS = số khung / tổng thời gian (đổi màu + phát hiện + CNN + theo dõi), KHÔNG tính giải mã, vẽ và ghi file.
Bỏ 20 khung đầu để làm nóng.

Chạy:
    python src/bench_fps.py --frames 300
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import ROOT, TAB_DIR  # noqa: E402
from detect import make_classifier  # noqa: E402
from video import Tracker, detect_frame, load_config, published, scale_to_fps  # noqa: E402

CONFIGS = ("baseline", "thu_lan1", "thu_lan2", "config")
VIDEOS = ("video_02", "video_03")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    n, rows = ap.parse_args().frames, []
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / f"{v}.mp4"))
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 4)
        frames = [cap.read()[1] for _ in range(n + 20)]
        for c in CONFIGS:
            cfg = scale_to_fps(load_config(ROOT / "config" / f"{c}.json"), fps)
            clf, tr, t0 = make_classifier(cfg["model"]), Tracker(cfg["track"]), 0.0
            for i, f in enumerate(frames):
                if i == 20:
                    t0 = time.perf_counter()
                published(i, detect_frame(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), clf, cfg), tr, cfg)
            dt = time.perf_counter() - t0
            rows.append({"video": v, "config": c, "frames": n, "ms": round(1000 * dt / n, 1), "fps": round(n / dt, 1),
                         "torch_threads": torch.get_num_threads(), "python": platform.python_version()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TAB_DIR / "video_fps.csv", index=False)


if __name__ == "__main__":
    main()
