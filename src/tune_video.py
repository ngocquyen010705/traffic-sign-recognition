"""Chọn ngưỡng tin cậy và tham số theo dõi trên dữ liệu PHÁT TRIỂN — KHÔNG đụng video_02, video_03.

Điểm chọn = trung bình của (F1 sự kiện trên video_01) và (tỉ lệ đúng trên 590 ảnh gốc GTSRB tập val, tối đa 40 ảnh/lớp).
Cần vế thứ hai vì video_01 chỉ có 5 trong 15 lớp và ảnh nền khó cũng lấy từ chính nó: lần đầu chọn chỉ theo
video_01, hệ thống đạt F1 0.78 ở đó nhưng bỏ sót mọi biển của video_02 (xem báo cáo, mục 5.2).

Các mô hình cùng dùng một tập ứng viên, nên bước tạo ứng viên + CNN chỉ chạy một lần (chia nhiều tiến trình); sau đó
thử mọi cách kết hợp mô hình và lưới tham số trên kết quả giữ trong RAM.

Chạy:
    python src/tune_video.py            # -> results/tables/video_tuning.csv
"""
from __future__ import annotations

import copy
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import CLASSES, RAW_DIR, ROOT, TAB_DIR, load_splits, load_subset, read_rgb  # noqa: E402
from detect import CFG, LABEL2ID, Classifier, square_crop  # noqa: E402
from video import CSV_COLS, Tracker, frame_candidates, frames_of, load_config, published, select  # noqa: E402
from video_eval import evaluate, load_gt  # noqa: E402

DEV = "video_01"
NETS = ("video_lan1", "video_lan2", "video")
MODELS = (("video_lan2",), ("video",), ("video_lan2", "video"), ("video_lan1", "video"), NETS)
GRID = {"conf": (0.5, 0.6, 0.7), "min_hits": (8, 12), "stitch_gap": (0, 25)}


def raw(rgb: np.ndarray, nets: list, cfg: dict) -> tuple[list, np.ndarray]:
    """Ứng viên và xác suất của TỪNG mạng: (danh sách ứng viên, mảng (số mạng, số ứng viên, 16))."""
    c = frame_candidates(rgb, cfg)
    crops = [square_crop(rgb, k["box"], {**CFG, **cfg["detect"]}["pad"]) for k in c]
    return [{"box": k["box"], "color": k["color"]} for k in c], np.stack([f(crops) for f in nets])


def combine(frame: tuple, model: tuple) -> list[dict]:
    c, P = frame
    return select(c, P[[NETS.index(m) for m in model]].mean(0), CFG["nms_iou"])


def val_raw(cfg: dict, per_class: int = 40) -> tuple[list, np.ndarray]:
    """Ảnh gốc GTSRB (val) qua đúng bước tạo ứng viên + CNN của video."""
    _, y, _, _ = load_subset()
    va, meta = load_splits()["val"], pd.read_csv(ROOT / "data" / "subset" / "meta.csv")
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.permutation(va[y[va] == k])[:per_class] for k in range(15)])
    c = copy.deepcopy(cfg)
    c["track"]["min_size_px"] = 8                                       # ảnh đơn: biển chiếm gần hết khung
    nets = [Classifier(m) for m in NETS]
    return [raw(read_rgb(RAW_DIR / meta.at[i, "file"]), nets, c) for i in pick], y[pick]


def val_scores(frames: list, y: np.ndarray, model: tuple) -> np.ndarray:
    """Điểm của dự đoán ĐÚNG tốt nhất trên mỗi ảnh, 0 nếu không có."""
    return np.array([max([d["score"] for d in combine(f, model) if d["prob"].argmax() == k], default=0.0)
                     for f, k in zip(frames, y)])


def _chunk(a: tuple) -> list:
    path, cfg, lo, hi = a
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    nets, out = [Classifier(m) for m in NETS], []
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for _ in range(lo, hi):
        ok, bgr = cap.read()
        if ok:
            h = int(cfg["roi"][3] * bgr.shape[0])                       # ROI của đề tài chỉ cắt phần dưới khung
            out.append(raw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[:h], nets, cfg))
    return out


def replay(dets: list, fps: float, cfg: dict) -> pd.DataFrame:
    tr, rows = Tracker(cfg["track"]), []
    for i, d in enumerate(dets):
        for p in published(i, d, tr, cfg):
            rows.append([i, i / fps, p["track_id"], p["class_id"], p["class_name"], p["score"], *p["box"]])
    return pd.DataFrame(rows, columns=CSV_COLS)


_FRAMES = None


def _init(frames: list) -> None:
    global _FRAMES
    _FRAMES = frames


def _grid(a: tuple) -> list[dict]:
    """Một cách kết hợp mô hình × một ngưỡng conf, thử mọi tham số theo dõi."""
    model, conf, fps, cfg, gt, ve = a
    dets, out = [combine(f, model) for f in _FRAMES], []
    for g in (dict(zip(list(GRID)[1:], v)) for v in itertools.product(*list(GRID.values())[1:])):
        c = copy.deepcopy(cfg)
        c["detect"]["conf"] = conf
        c["track"].update(g)
        m, _, _ = evaluate(replay(dets, fps, c), gt, fps)
        out.append({"model": "+".join(model), "conf": conf, **g, "diem_chon": round((m["f1"] + ve) / 2, 4),
                    "gtsrb_val_e2e": round(ve, 4),
                    **{k: round(m[k], 4) for k in ("tp", "fp", "fn", "precision", "recall", "f1", "frame_f1")}})
    return out


def main() -> None:
    cfg = load_config(ROOT / "config" / "config.json")
    vf, y = val_raw(cfg)
    S = {m: val_scores(vf, y, m) for m in MODELS}
    pd.DataFrame([{"model": "+".join(m), "conf": c, "ALL": (s >= c).mean(),
                   **{CLASSES[LABEL2ID[k]][0]: (s[y == k] >= c).mean() for k in range(15)}}
                  for m, s in S.items() for c in GRID["conf"]]).round(3).to_csv(TAB_DIR / "video_val_e2e.csv", index=False)
    path = ROOT / "data" / "videos" / f"{DEV}.mp4"
    (fps, _, _, n), gen = frames_of(path)
    gen.close()
    with ProcessPoolExecutor(4) as ex:
        frames = sum(ex.map(_chunk, [(path, cfg, n * k // 4, n * (k + 1) // 4) for k in range(4)]), [])
    jobs = [(m, c, fps, cfg, load_gt()[DEV], float((S[m] >= c).mean())) for m in MODELS for c in GRID["conf"]]
    with ProcessPoolExecutor(5, initializer=_init, initargs=(frames,)) as ex:
        df = pd.DataFrame(sum(ex.map(_grid, jobs), [])).sort_values(["diem_chon", "frame_f1"], ascending=False)
    df.to_csv(TAB_DIR / "video_tuning.csv", index=False)
    print(df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
