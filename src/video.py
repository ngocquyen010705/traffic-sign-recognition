"""Nhận dạng biển báo trên VIDEO: đọc MP4 -> phát hiện từng khung -> theo dõi + bỏ phiếu -> video, CSV, ảnh bằng chứng.

    1. Mỗi khung: ứng viên màu/hình (detect.candidates) -> CNN -> véc-tơ xác suất cho từng ứng viên
    2. Bộ theo dõi nối ứng viên giữa các khung theo IoU + khoảng cách tâm (không cần huấn luyện)
    3. Bỏ phiếu: lớp của một biển = argmax của xác suất TRUNG BÌNH trên mọi khung đã thấy
    4. Biển mất dấu rồi hiện lại gần chỗ cũ trong thời gian ngắn giữ nguyên ID (track.stitch_gap)
    5. Chỉ công bố khi thấy đủ `min_hits` khung, điểm trung bình ≥ `conf`, và lớp không phải 'khác'

Chạy:
    python src/video.py --input data/videos/video_02.mp4
    python src/video.py --input data/videos/video_02.mp4 --config config/baseline.json --output outputs/baseline
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import CLASSES, ROOT  # noqa: E402
from detect import CFG, LABEL2ID, candidates, iou, make_classifier, nms, square_crop  # noqa: E402

DEFAULT = {
    "model": "video",                # 'fc' | 'open16' | 'video'… hoặc danh sách mô hình 16 lớp để lấy trung bình
    "roi": [0.0, 0.0, 1.0, 1.0],     # vùng xử lý theo tỉ lệ khung hình: x1, y1, x2, y2
    "detect": {},                    # ghi đè các khóa của detect.CFG
    "extra_passes": [],              # các lượt tạo ứng viên bổ sung: mỗi phần tử ghi đè thêm lên "detect"
    "track": {"enabled": True, "min_hits": 5, "max_age": 8, "iou_min": 0.2, "dist_max": 1.0,
              "size_ratio_max": 1.8, "min_size_px": 14,
              "stitch_gap": 0},          # >0: track mới cùng lớp, gần chỗ track cũ vừa mất ≤ số khung này -> dùng lại ID
}
CSV_COLS = ["frame", "time_s", "track_id", "class_id", "class_name", "score", "x1", "y1", "x2", "y2"]
EVENT_COLS = ["track_id", "class_id", "class_name", "score", "first_frame", "last_frame", "start_s", "end_s",
              "n_hits", "max_size_px", "evidence"]


# ===================================================================== cấu hình
def load_config(path: str | Path | None) -> dict:
    """Đọc JSON, trộn với DEFAULT; khóa lạ hoặc ROI sai -> báo lỗi rõ ràng."""
    cfg = json.loads(json.dumps(DEFAULT))
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Không thấy file cấu hình: {p}")
        user = json.loads(p.read_text(encoding="utf-8"))
        for k, v in user.items():
            if k.startswith("_"):                          # dòng chú thích trong JSON
                continue
            if k not in cfg:
                raise ValueError(f"Khóa cấu hình không hợp lệ: {k!r} (hợp lệ: {sorted(cfg)})")
            if isinstance(cfg[k], dict):
                bad = set(v) - set(CFG if k == "detect" else DEFAULT[k]) - {"kernel"}
                if bad:
                    raise ValueError(f"Khóa không hợp lệ trong {k!r}: {sorted(bad)}")
                cfg[k].update(v)
            else:
                cfg[k] = v
    for i, v in enumerate(cfg["extra_passes"]):
        if set(v) - set(CFG) - {"kernel"}:
            raise ValueError(f"Khóa không hợp lệ trong extra_passes[{i}]: {sorted(set(v) - set(CFG) - {'kernel'})}")
    x1, y1, x2, y2 = cfg["roi"]
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"ROI phải thỏa 0 ≤ x1 < x2 ≤ 1 và 0 ≤ y1 < y2 ≤ 1, đang là {cfg['roi']}")
    return cfg


def scale_to_fps(cfg: dict, fps: float, ref: float = 25.0) -> dict:
    """min_hits / max_age khai báo theo video 25 FPS -> số khung tương đương cùng thời gian ở FPS thật."""
    t = dict(cfg["track"])
    if t["enabled"]:
        t["min_hits"], t["max_age"] = (max(1, round(t[k] * fps / ref)) for k in ("min_hits", "max_age"))
        t["stitch_gap"] = round(t["stitch_gap"] * fps / ref)
    return {**cfg, "track": t}


# ===================================================================== phát hiện 1 khung
_POOL = ThreadPoolExecutor(3)


def frame_candidates(rgb: np.ndarray, cfg: dict) -> list[dict]:
    """Hợp các lượt tạo ứng viên (ngưỡng màu khác nhau), bỏ hộp gần như trùng (IoU > 0.7)."""
    dcfg, out, tc = {**CFG, **cfg["detect"]}, [], cfg["track"]
    passes, hsv = [{**dcfg, **over} for over in [{}] + cfg["extra_passes"]], cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # các lượt độc lập nhau; OpenCV nhả GIL nên chạy song song bằng luồng có lợi, thứ tự kết quả giữ nguyên
    run = _POOL.map if len(passes) > 1 else map
    for found in run(lambda c: candidates(rgb, c, hsv)[0], passes):
        for c in found:
            s = max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) + 1
            if s >= tc["min_size_px"] and all(iou(c["box"], k["box"]) <= 0.7 for k in out):
                out.append(c)
    return out


def detect_frame(rgb: np.ndarray, clf, cfg: dict) -> list[dict]:
    """Mọi ứng viên trong ROI kèm véc-tơ xác suất 16 chiều (cột 15 = 'khác'; mô hình 15 lớp thì = 0)."""
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = cfg["roi"]
    ox, oy = int(x1 * W), int(y1 * H)
    sub = rgb[oy:int(y2 * H), ox:int(x2 * W)]
    dcfg = {**CFG, **cfg["detect"]}
    cands = frame_candidates(sub, cfg)
    probs = clf([square_crop(sub, c["box"], dcfg["pad"]) for c in cands])
    return select(cands, probs, dcfg["nms_iou"], ox, oy)


def select(cands: list[dict], probs: np.ndarray, nms_iou: float, ox: int = 0, oy: int = 0) -> list[dict]:
    """Gắn xác suất vào ứng viên, dời về tọa độ khung gốc rồi bỏ hộp chồng lấn."""
    out = []
    for c, p in zip(cands, probs):
        q = np.zeros(16, np.float32)
        q[:len(p)] = p
        bx = c["box"]
        out.append({"box": (bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy), "color": c["color"], "prob": q,
                    "score": float(q.max())})
    known = nms([d for d in out if d["prob"].argmax() != 15], nms_iou)      # biển trong 15 lớp được ưu tiên
    other = [d for d in out if d["prob"].argmax() == 15]                            # hơn vùng 'khác' đè lên nó
    return known + nms([d for d in other if all(iou(d["box"], k["box"]) <= nms_iou for k in known)],
                       nms_iou)


# ===================================================================== theo dõi
def center_size(b) -> tuple[float, float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, float(max(b[2] - b[0], b[3] - b[1]) + 1)


class Track:
    def __init__(self, tid: int, frame: int, det: dict):
        self.id, self.first, self.last = tid, frame, frame
        self.box, self.prob_sum, self.hits = det["box"], det["prob"].astype(np.float64).copy(), 1
        self.v = (0.0, 0.0)                                # vận tốc tâm, px/khung
        self.pub_id = None                                 # ID công bố (khác self.id khi nối với track cũ)

    def predict(self, frame: int) -> tuple:
        n = frame - self.last
        dx, dy = self.v[0] * n, self.v[1] * n
        return self.box[0] + dx, self.box[1] + dy, self.box[2] + dx, self.box[3] + dy

    def update(self, frame: int, det: dict) -> None:
        (a, b, _), (c, d, _) = center_size(self.box), center_size(det["box"])
        n = frame - self.last
        self.v = (0.5 * self.v[0] + 0.5 * (c - a) / n, 0.5 * self.v[1] + 0.5 * (d - b) / n)
        self.box, self.last = det["box"], frame
        self.prob_sum += det["prob"]
        self.hits += 1

    @property
    def label(self) -> int:
        return int(self.prob_sum.argmax())

    @property
    def score(self) -> float:
        return float(self.prob_sum.max() / self.hits)


class Tracker:
    """Nối tham lam: xét mọi cặp (track, ứng viên) theo điểm gần nhau giảm dần, mỗi bên dùng một lần."""

    def __init__(self, tcfg: dict):
        self.c, self.tracks, self._next, self.shown = tcfg, [], 1, {}

    def public_id(self, t: Track, frame: int, lab: int) -> int | None:
        """ID công bố của track. Có stitch_gap: nối với biển cùng lớp vừa công bố ở gần đó; None = biển đó đang được
        một track khác công bố ở chính khung này (một biển bị tách mảnh)."""
        gap = self.c["stitch_gap"]
        if t.pub_id is None:
            t.pub_id = t.id
            (x, y, s) = center_size(t.box)
            for pid, (f, box, cid) in self.shown.items():
                a, b, z = center_size(box)
                near = np.hypot(x - a, y - b) <= 2 * max(s, z) and max(s, z) / min(s, z) <= 2.5
                if gap and cid == lab and frame - f <= gap and near:
                    t.pub_id = pid
        if gap and t.pub_id in self.shown and self.shown[t.pub_id][0] == frame:
            return None
        self.shown[t.pub_id] = (frame, t.box, lab)
        return t.pub_id

    def _pairs(self, A: np.ndarray, B: np.ndarray) -> list[tuple[int, int]]:
        """Cặp (track, ứng viên) hợp lệ, điểm giảm dần. A: hộp dự đoán (T, 4), B: hộp ứng viên (D, 4).
        Điểm = IoU + 1 / (1 + d), d = khoảng cách tâm / cạnh hộp lớn hơn. Tính cả ma trận T×D một lần."""
        A, B = A[:, None, :], B[None, :, :]
        wa, ha, wb, hb = (X[..., k + 2] - X[..., k] + 1 for X in (A, B) for k in (0, 1))
        inter = np.maximum(0, np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]) + 1) * \
            np.maximum(0, np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]) + 1)
        o = inter / (wa * ha + wb * hb - inter)
        sa, sb = np.maximum(wa, ha), np.maximum(wb, hb)
        big = np.maximum(sa, sb)
        d = np.hypot((A[..., 0] + A[..., 2]) / 2 - (B[..., 0] + B[..., 2]) / 2,
                     (A[..., 1] + A[..., 3]) / 2 - (B[..., 1] + B[..., 3]) / 2) / big
        ok = (big / np.minimum(sa, sb) <= self.c["size_ratio_max"]) & ((o >= self.c["iou_min"]) | (d <= self.c["dist_max"]))
        i, j = np.nonzero(ok)
        order = np.lexsort((j, i, (o + 1 / (1 + d))[i, j]))[::-1]
        return list(zip(i[order].tolist(), j[order].tolist()))

    def step(self, frame: int, dets: list[dict]) -> list[tuple[Track, dict]]:
        self.tracks = [t for t in self.tracks if frame - t.last <= self.c["max_age"]]
        pairs = []
        if self.tracks and dets:
            pairs = self._pairs(np.array([t.predict(frame) for t in self.tracks], float),
                                np.array([d["box"] for d in dets], float))
        used_t, used_d, out = set(), set(), []
        for i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            self.tracks[i].update(frame, dets[j])
            out.append((self.tracks[i], dets[j]))
        for j, d in enumerate(dets):
            if j not in used_d:
                t = Track(self._next, frame, d)
                self._next += 1
                self.tracks.append(t)
                out.append((t, d))
        return out


def published(frame: int, dets: list[dict], tracker: Tracker, cfg: dict) -> list[dict]:
    """Biển được công bố ở khung này. track.enabled=False: từng khung tự quyết (không bỏ phiếu, không chờ)."""
    conf, tc, out = {**CFG, **cfg["detect"]}["conf"], cfg["track"], []
    if not tc["enabled"]:
        dets = [d for d in dets if d["prob"].argmax() != 15 and d["prob"].max() >= conf]
    for t, d in tracker.step(frame, dets):
        lab, sc = (t.label, t.score) if tc["enabled"] else (int(d["prob"].argmax()), float(d["prob"].max()))
        if tc["enabled"] and (t.hits < tc["min_hits"] or lab == 15 or sc < conf):
            continue
        pid = tracker.public_id(t, frame, lab)
        if pid is None:
            continue
        cid = LABEL2ID[lab]
        out.append({"track_id": pid, "class_id": cid, "class_name": CLASSES[cid][0], "score": sc,
                    "box": d["box"], "hits": t.hits})
    return out


# ===================================================================== vẽ
_FONT = None


def _put_text(bgr: np.ndarray, items: list[tuple[str, int, int, tuple]]) -> np.ndarray:
    """Chữ tiếng Việt có dấu: cv2.putText không hỗ trợ -> dùng Pillow (chỉ khi có chữ cần vẽ)."""
    global _FONT
    from PIL import Image, ImageDraw, ImageFont
    if _FONT is None:
        import matplotlib
        _FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 20)
    im = Image.fromarray(bgr[..., ::-1])
    dr = ImageDraw.Draw(im)
    for s, x, y, col in items:
        l, t, r, b = dr.textbbox((x, y), s, font=_FONT)
        dx = min(0, bgr.shape[1] - r - 4)
        dr.rectangle((l - 3 + dx, t - 3, r + 3 + dx, b + 3), fill=(0, 0, 0))
        dr.text((x + dx, y), s, font=_FONT, fill=col)
    return np.asarray(im)[..., ::-1].copy()


def draw_frame(bgr: np.ndarray, pubs: list[dict], cfg: dict, header: str) -> np.ndarray:
    H, W = bgr.shape[:2]
    out = bgr.copy()
    x1, y1, x2, y2 = cfg["roi"]
    if cfg["roi"] != [0.0, 0.0, 1.0, 1.0]:
        cv2.rectangle(out, (int(x1 * W), int(y1 * H)), (int(x2 * W) - 1, int(y2 * H) - 1), (200, 200, 0), 1)
    items = [(header, 10, 8, (255, 255, 255))]
    for p in pubs:
        a, b, c, d = p["box"]
        cv2.rectangle(out, (a - 3, b - 3), (c + 3, d + 3), (0, 255, 0), 3)
        items.append((f"#{p['track_id']} {p['class_name']} {p['score']:.2f}", a, max(b - 32, 34), (0, 255, 0)))
    return _put_text(out, items)


# ===================================================================== xử lý cả video
def frames_of(path: str | Path):
    """(fps, w, h, n) và bộ sinh khung BGR. Báo lỗi rõ nếu file thiếu / không giải mã được."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không thấy video: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video (sai định dạng hoặc hỏng): {p}")
    meta = (cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(3)), int(cap.get(4)), int(cap.get(7)))

    def gen():
        try:
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f
        finally:
            cap.release()
    return meta, gen()


def process_video(path: str | Path, cfg: dict, clf, out_dir: str | Path, write_video: bool = True,
                  max_frames: int | None = None, log=print) -> dict:
    """Chạy trọn pipeline trên một video. Trả dict tóm tắt; ghi <tên>_annotated.mp4, _detections.csv, _events.csv,
    evidence/<tên>_*.jpg và <tên>_summary.json."""
    path, out_dir = Path(path), Path(out_dir)
    ev_dir = out_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (fps, W, H, n_total), gen = frames_of(path)
    cfg = scale_to_fps(cfg, fps)
    name, tracker, rows, events = path.stem, Tracker(cfg["track"]), [], {}
    vw = cv2.VideoWriter(str(out_dir / f"{name}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) \
        if write_video else None
    t_algo, n = 0.0, 0
    t_all = time.perf_counter()
    for n, bgr in enumerate(gen, 1):
        i = n - 1
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pubs = published(i, detect_frame(rgb, clf, cfg), tracker, cfg)
        t_algo += time.perf_counter() - t0
        for p in pubs:
            x1, y1, x2, y2 = p["box"]
            rows.append([i, round(i / fps, 3), p["track_id"], p["class_id"], p["class_name"], round(p["score"], 4),
                         x1, y1, x2, y2])
            size = max(x2 - x1, y2 - y1) + 1
            e = events.setdefault(p["track_id"], {"first": i, "size": 0, "votes": {}})
            e["last"], e["hits"] = i, p["hits"]
            e["votes"][p["class_id"]] = e["votes"].get(p["class_id"], 0) + 1
            if size > e["size"]:                           # ảnh bằng chứng = lúc biển to nhất
                m = size
                e.update(size=size, score=p["score"], crop=bgr[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m].copy())
        if vw is not None:
            head = f"{name}  t = {i / fps:6.2f} s   {n / max(t_algo, 1e-9):5.1f} FPS"
            vw.write(draw_frame(bgr, pubs, cfg, head))
        if n % 1000 == 0:
            log(f"    {name}: {n}/{n_total} khung, {n / t_algo:.1f} FPS xử lý")
        if max_frames and n >= max_frames:
            break
    gen.close()
    if vw is not None:
        vw.release()
    if n == 0:
        raise ValueError(f"Video không có khung hình đọc được: {path}")
    ev_rows = []
    for tid, e in events.items():
        cid = max(e["votes"], key=e["votes"].get)
        f = f"{name}_{tid:04d}_class{cid:02d}_{e['first'] / fps:06.1f}s.jpg"
        cv2.imencode(".jpg", e["crop"])[1].tofile(str(ev_dir / f))
        ev_rows.append([tid, cid, CLASSES[cid][0], round(e["score"], 4), e["first"], e["last"],
                        round(e["first"] / fps, 2), round(e["last"] / fps, 2), e["hits"], e["size"], f"evidence/{f}"])
    pd.DataFrame(rows, columns=CSV_COLS).to_csv(out_dir / f"{name}_detections.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ev_rows, columns=EVENT_COLS).to_csv(out_dir / f"{name}_events.csv", index=False, encoding="utf-8-sig")
    summ = {"video": path.name, "width": W, "height": H, "fps_video": round(fps, 3), "frames": n,
            "algo_ms_per_frame": round(1000 * t_algo / n, 2), "algo_fps": round(n / t_algo, 2),
            "wall_fps_ca_doc_ghi": round(n / (time.perf_counter() - t_all), 2), "n_events": len(ev_rows)}
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Nhận dạng biển báo trên video")
    ap.add_argument("--input", nargs="+", required=True, help="một hoặc nhiều file video")
    ap.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    ap.add_argument("--output", default=str(ROOT / "outputs"))
    ap.add_argument("--no-video", action="store_true", help="chỉ xuất CSV + ảnh, không ghi MP4")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--threads", type=int, help="số luồng CPU cho PyTorch/OpenCV")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
        cv2.setNumThreads(a.threads)
    try:
        cfg = load_config(a.config)
        clf = make_classifier(cfg["model"])
        for v in a.input:
            print(json.dumps(process_video(v, cfg, clf, a.output, not a.no_video, a.max_frames), ensure_ascii=False))
    except (FileNotFoundError, ValueError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
