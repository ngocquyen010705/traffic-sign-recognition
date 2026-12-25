"""Làm dày nhãn video: từ các mốc đánh dấu bằng mắt (cách ~1 s) -> vị trí mỗi 0.2 s bằng khớp mẫu (template matching).

Camera rung nên nội suy thẳng giữa hai mốc lệch tới vài chục px. Ở đây mẫu ảnh cắt tại mốc được dò từng khung
quanh vị trí trước đó (tiến từ mốc đầu, lùi từ mốc sau, gặp nhau ở giữa). KHÔNG dùng bộ phát hiện hay CNN,
nên nhãn không bị "nhìn trước" kết quả của hệ thống đang được đánh giá.

Chạy:
    python src/refine_labels.py         # gt_keyframes.csv -> gt_signs.csv + results/figures/gt_check_*.jpg để duyệt mắt
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import FIG_DIR, ROOT  # noqa: E402

LAB = ROOT / "data" / "videos" / "labels"
P = 200                                                     # viền phản xạ để biển sát mép vẫn cắt được


def match(img: np.ndarray, tpl: np.ndarray, cx: float, cy: float, rad: int, scales) -> tuple:
    """Tìm mẫu quanh (cx, cy) ± rad; trả (điểm NCC, cx, cy, tỉ lệ)."""
    best = (-1.0, cx, cy, 1.0)
    for s in scales:
        t = cv2.resize(tpl, None, fx=s, fy=s) if s != 1 else tpl
        h, w = t.shape[:2]
        x0, y0 = int(max(cx + P - w / 2 - rad, 0)), int(max(cy + P - h / 2 - rad, 0))
        win = img[y0:y0 + h + 2 * rad, x0:x0 + w + 2 * rad]
        if win.shape[0] < h or win.shape[1] < w:
            continue
        r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, (a, b) = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (v, x0 + a + w / 2 - P, y0 + b + h / 2 - P, s)
    return best


def cut(img, cx, cy, size):
    r = int(round(size * 0.8))
    x, y = int(round(cx + P)), int(round(cy + P))
    return img[max(y - r, 0):y + r, max(x - r, 0):x + r].copy()


def follow(frames: dict, order: list[int], cx, cy, size) -> dict:
    """Dò mẫu qua các khung theo `order`; khung đầu tiên canh lại mốc vẽ tay trong ±0 px (giữ nguyên)."""
    tpl, out = cut(frames[order[0]], cx, cy, size), {order[0]: (cx, cy, size)}
    for f in order[1:]:
        v, x, y, s = match(frames[f], tpl, cx, cy, max(24, int(0.9 * size)), (0.97, 1.0, 1.03))
        if v < 0.35:                                        # mờ/che: giữ vị trí cũ, chờ khung sau
            out[f] = (cx, cy, size)
            continue
        cx, cy, size = x, y, size * s
        tpl = cut(frames[f], cx, cy, size)
        out[f] = (cx, cy, size)
    return out


def main() -> None:
    kf = pd.read_csv(LAB / "gt_keyframes.csv", encoding="utf-8-sig")
    rows = []
    for vid, gv in kf.groupby("video"):
        cap = cv2.VideoCapture(str(ROOT / "data" / "videos" / f"{vid}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        need = set()
        for _, g in gv.groupby("event_id"):
            need |= set(range(int(g["start_s"].iloc[0] * fps), int(g["end_s"].iloc[0] * fps) + 1))
        fr, i = {}, 0
        tiles = []
        while i <= max(need):
            if not cap.grab():
                break
            if i in need:
                fr[i] = cv2.copyMakeBorder(cap.retrieve()[1], P, P, P, P, cv2.BORDER_REFLECT)
            i += 1
        for eid, g in gv.groupby("event_id"):
            g = g.sort_values("t_s")
            s, e = float(g["start_s"].iloc[0]), float(g["end_s"].iloc[0])
            K = [(min(max(int(round(r.t_s * fps)), int(s * fps)), max(fr)), r.cx, r.cy, r.size_px) for r in g.itertuples()]
            pos = {}
            pos.update(follow(fr, list(range(K[0][0], int(s * fps) - 1, -1)), *K[0][1:]))
            last = min(int(e * fps), max(fr))
            pos.update(follow(fr, list(range(K[-1][0], last + 1)), *K[-1][1:]))
            for a, b in zip(K[:-1], K[1:]):
                m = (a[0] + b[0]) // 2
                pos.update(follow(fr, list(range(a[0], m + 1)), *a[1:]))
                pos.update(follow(fr, list(range(b[0], m, -1)), *b[1:]))
            step = max(1, int(round(0.2 * fps)))
            fs = sorted(set(list(range(min(pos), max(pos) + 1, step)) + [k[0] for k in K] + [max(pos)]))
            for f in fs:
                x, y, z = pos[f]
                rows.append([eid, vid, g["class_id"].iloc[0], s, e, round(f / fps, 3), round(x, 1), round(y, 1),
                             round(z, 1), g["note"].iloc[0]])
            for f in np.linspace(min(pos), max(pos), 12).astype(int):
                x, y, z = pos[f]
                r = int(max(1.3 * z, 24))
                c = cv2.copyMakeBorder(fr[f], P, P, P, P, cv2.BORDER_CONSTANT)[int(y) + 2 * P - r:int(y) + 2 * P + r,
                                                                             int(x) + 2 * P - r:int(x) + 2 * P + r]
                if c.size == 0:
                    c = np.zeros((10, 10, 3), np.uint8)
                c = cv2.resize(c, (130, 130), interpolation=cv2.INTER_CUBIC)
                q = int(65 * z / (2 * r) * 2 / 1)
                cv2.rectangle(c, (65 - q // 2 * 1, 65 - q // 2), (65 + q // 2, 65 + q // 2), (0, 255, 0), 1)
                cv2.putText(c, f"{eid} {f / fps:.1f}", (2, 12), 0, 0.4, (0, 255, 255), 1)
                tiles.append(c)
        cv2.imencode(".jpg", np.vstack([np.hstack(tiles[k:k + 12]) for k in range(0, len(tiles), 12)]))[1].tofile(
            str(FIG_DIR / f"gt_check_{vid}.jpg"))
    df = pd.DataFrame(rows, columns=kf.columns)
    df.to_csv(LAB / "gt_signs.csv", index=False, encoding="utf-8-sig")
    print(f"{df['event_id'].nunique()} biển, {len(df)} mốc -> gt_signs.csv")


if __name__ == "__main__":
    main()
