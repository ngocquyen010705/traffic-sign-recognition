"""Đánh giá video so với nhãn data/videos/labels/gt_signs.csv.

Nhãn: mỗi biển thật là một SỰ KIỆN với tâm + cạnh hộp mỗi ~0.2 s (refine_labels.py); giữa hai mốc nội suy tuyến tính.
Khớp: một hộp trùng biển thật khi cùng lớp và tâm lệch ≤ max(cạnh, 20 px) (cạnh nhãn chỉ gần đúng nên không dùng IoU).
Mức SỰ KIỆN  : TP = biển thật có ≥ 1 track đúng; FP = track sai lớp / không có biển / đếm trùng; FN = biển bị bỏ sót.
Mức KHUNG    : precision = hộp đúng / hộp công bố; recall = khung có biển ≥ 20 px được phát hiện.
Biển không bao giờ đạt MIN_EVAL_PX px không tính FN (và phát hiện đúng nó cũng không tính FP).

Chạy (sau khi đã chạy video.py):
    python src/video_eval.py --pred outputs --videos video_02 video_03
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import CLASSES, ROOT  # noqa: E402

GT_FILE = ROOT / "data" / "videos" / "labels" / "gt_signs.csv"
MIN_EVAL_PX = 20


def load_gt(path=GT_FILE) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for eid, g in pd.read_csv(path, encoding="utf-8-sig").groupby("event_id"):
        g = g.sort_values("t_s")
        out.setdefault(g["video"].iloc[0], []).append(
            {"id": eid, "class_id": int(g["class_id"].iloc[0]), "start": float(g["start_s"].iloc[0]),
             "end": float(g["end_s"].iloc[0]), "note": g["note"].iloc[0], "max_size": float(g["size_px"].max()),
             "t": g["t_s"].to_numpy(float), "xyz": g[["cx", "cy", "size_px"]].to_numpy(float)})
    return out


def gt_at(e: dict, t: float) -> tuple[float, float, float]:
    """Tâm và cạnh của biển tại thời điểm t; ngoài hai mốc biên thì ngoại suy tuyến tính từ 2 mốc gần nhất."""
    T, P = e["t"], e["xyz"]
    if len(T) == 1:
        return tuple(P[0])
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
    w = (t - T[i]) / (T[i + 1] - T[i])
    p = P[i] + w * (P[i + 1] - P[i])
    return float(p[0]), float(p[1]), max(float(p[2]), 8.0)


def hit(e: dict, t: float, cid: int, box) -> bool:
    if cid != e["class_id"] or not e["start"] - 0.5 <= t <= e["end"] + 0.5:
        return False
    x, y, s = gt_at(e, t)
    return float(np.hypot((box[0] + box[2]) / 2 - x, (box[1] + box[3]) / 2 - y)) <= max(s, 20.0)


def evaluate(dets: pd.DataFrame, gt: list[dict], fps: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """dets: CSV của video.py. Trả (chỉ số, bảng từng biển thật, bảng từng track)."""
    m = [next((e["id"] for e in gt if hit(e, r.time_s, r.class_id, (r.x1, r.y1, r.x2, r.y2))), "")
         for r in dets.itertuples()]
    d = dets.assign(gt=m)
    tr, owner = [], {}
    for tid, g in d.groupby("track_id"):
        # lớp của track = lớp chiếm đa số; track đúng khi ≥ 50% khung của nó nằm trên cùng một biển thật
        top = g.loc[g["gt"] != "", "gt"].value_counts()
        ok = len(top) > 0 and top.iloc[0] >= 0.5 * len(g)
        eid = top.index[0] if ok else ""
        dup = ok and eid in owner
        if ok and not dup:
            owner[eid] = tid
        cid = int(g["class_id"].mode().iloc[0])
        tr.append({"track_id": tid, "class_id": cid, "class_name": CLASSES[cid][0], "start_s": g["time_s"].min(),
                   "end_s": g["time_s"].max(), "n": len(g), "score": g["score"].max(), "gt": eid,
                   "ket_qua": "trùng" if dup else "đúng" if ok else "sai"})
    tr = pd.DataFrame(tr, columns=["track_id", "class_id", "class_name", "start_s", "end_s", "n", "score", "gt", "ket_qua"])
    main = [e for e in gt if e["max_size"] >= MIN_EVAL_PX]
    ev = pd.DataFrame([{"event_id": e["id"], "class_name": CLASSES[e["class_id"]][0], "start_s": e["start"],
                        "end_s": e["end"], "max_size_px": e["max_size"], "tinh_diem": e in main,
                        "phat_hien": e["id"] in owner, "note": e["note"]} for e in gt])
    tp, small = sum(e["id"] in owner for e in main), sum(e["id"] in owner for e in gt if e not in main)
    fp, fn = len(tr) - tp - small, len(main) - tp
    need = got = 0
    seen = set(zip(d["frame"], d["gt"]))
    for e in gt:
        for f in range(int(np.ceil(e["start"] * fps)), int(e["end"] * fps) + 1):
            if gt_at(e, f / fps)[2] >= MIN_EVAL_PX:
                need += 1
                got += (f, e["id"]) in seen
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    ok_f = int((d["gt"] != "").sum())
    fP, fR = ok_f / max(len(d), 1), got / max(need, 1)
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    return ({"n_bien": len(main), "tp": tp, "fp": fp, "fn": fn, "precision": P, "recall": R, "f1": f1(P, R),
             "khung_dung": ok_f, "khung_cong_bo": len(d), "khung_can": need, "khung_bat_duoc": got,
             "frame_precision": fP, "frame_recall": fR, "frame_f1": f1(fP, fR)}, ev, tr)


def pooled(rows: list[dict]) -> dict:
    """Gộp nhiều video bằng cách CỘNG tp/fp/fn (video ít biển không bị phóng đại như trung bình cộng)."""
    s = {k: sum(r[k] for r in rows) for k in ("n_bien", "tp", "fp", "fn", "khung_dung", "khung_cong_bo", "khung_can",
                                            "khung_bat_duoc")}
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    P, R = s["tp"] / max(s["tp"] + s["fp"], 1), s["tp"] / max(s["tp"] + s["fn"], 1)
    fP, fR = s["khung_dung"] / max(s["khung_cong_bo"], 1), s["khung_bat_duoc"] / max(s["khung_can"], 1)
    return {**s, "precision": P, "recall": R, "f1": f1(P, R), "frame_precision": fP, "frame_recall": fR,
            "frame_f1": f1(fP, fR)}


def eval_dir(pred: Path, videos: list[str], gt_file=GT_FILE):
    gt, rows, evs, trs = load_gt(gt_file), [], [], []
    for v in videos:
        f = Path(pred) / f"{v}_detections.csv"
        if not f.exists():
            raise FileNotFoundError(f"Chưa có {f} — chạy src/video.py cho {v} trước")
        import json
        fps = json.loads((Path(pred) / f"{v}_summary.json").read_text(encoding="utf-8"))["fps_video"]
        m, ev, tr = evaluate(pd.read_csv(f, encoding="utf-8-sig"), gt.get(v, []), fps)
        rows.append({"video": v, **m})
        evs.append(ev.assign(video=v))
        trs.append(tr.assign(video=v))
    return pd.DataFrame(rows + [{"video": "GỘP", **pooled(rows)}]).round(4), pd.concat(evs), pd.concat(trs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(ROOT / "outputs"))
    ap.add_argument("--videos", nargs="+", default=["video_02", "video_03"])
    a = ap.parse_args(argv)
    try:
        m, ev, tr = eval_dir(Path(a.pred), a.videos)
    except FileNotFoundError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    for n, df in (("metrics", m), ("gt_events", ev), ("tracks", tr)):
        df.to_csv(Path(a.pred) / f"eval_{n}.csv", index=False, encoding="utf-8-sig")
    print(m.to_string(index=False), "\n", ev.to_string(index=False), "\n", tr.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
