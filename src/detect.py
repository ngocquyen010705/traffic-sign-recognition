"""Ngày 6 — Pipeline end-to-end: ảnh -> mask màu -> ứng viên -> phân loại CNN -> NMS -> vẽ kết quả.

    1. Mask HSV đỏ (2 khoảng Hue) + xanh  (b2_color), ở ĐỘ PHÂN GIẢI GỐC
    2. Opening (bỏ đốm) rồi closing (nối viền đỏ bị đứt); kernel co giãn theo kích thước ảnh
    3. Vùng liên thông -> lọc: diện tích, tỉ lệ cạnh, extent = diện tích bao lồi / diện tích bbox
         tròn ≈ 0.785, bát giác ≈ 0.83, tam giác ≈ 0.5, HÌNH CHỮ NHẬT ≈ 1.0  -> giữ [0.40, 0.90]
         (loại được các khúc cột sơn đỏ-trắng — rất phổ biến ở VN)
    4. Cắt vùng (vuông hóa, nới 5% vì ảnh train là ROI cắt sát) -> 48×48 -> CNN -> softmax
    5. Loại ứng viên có độ tin cậy < ngưỡng (biển ngoài 15 lớp, vùng rác) -> NMS theo IoU

Chạy:
    python src/detect.py                       # đánh giá GTSRB gốc + 13 ảnh đường phố + hình
    python src/detect.py --image duong/dan.jpg # chạy 1 ảnh, lưu results/figures/detect/
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import (CLASS_IDS, CLASSES, FIG_DIR, RAW_DIR, ROOT, TAB_DIR,  # noqa: E402
                     load_splits, load_subset, read_rgb, resize_to)
from b2_color import blue_mask, red_mask  # noqa: E402

STREET_DIR = ROOT / "data" / "street"
MODEL_DIR = ROOT / "data" / "models"
DET_DIR = FIG_DIR / "detect"
LABEL2ID = {i: c for i, c in enumerate(CLASS_IDS)}           # nhãn 0..14 -> class_id GTSRB

CFG = {
    "min_area_frac": 0.001,   # vùng ≥ 0.1% diện tích ảnh
    "min_area_px": 30,
    "min_side_px": 10,
    "aspect": (0.5, 2.0),     # w/h
    "extent": (0.40, 0.90),   # diện tích bao lồi / diện tích bbox
    "pad": -0.10,             # chọn trên val: hộp từ mask (đã nới S/V + nối mảnh) rộng hơn ROI -> thu 10%
    "conf": 0.90,             # ngưỡng softmax
    "nms_iou": 0.3,
    "k_min": 1,               # kernel morphology tối thiểu (1 = tắt với ảnh nhỏ)
    # ---- các giá trị dưới đây được CHỌN TRÊN ẢNH GỐC TẬP VAL (detect_tuning_val.csv), không theo test
    "join": 2,                # số lần dilate 3×3 để NỐI mảnh viền trước khi tách vùng (hộp lấy trên pixel gốc)
    "equalize_v": True,       # cân bằng histogram kênh V trước khi lấy ngưỡng (ảnh tối)
    "s_min": 50, "v_min": 30,  # ngưỡng S, V cho mask ĐỎ   (b2_color dùng 70, 50)
    "bs_min": 60, "bv_min": 30,  # ngưỡng S, V cho mask XANH (b2_color dùng 80, 40)
    "consistency": False,     # True: lớp dự đoán phải cùng MÀU với mask sinh ra ứng viên (val: làm GIẢM e2e -> tắt)
}
CFG_DAY1 = {**CFG, "join": 0, "equalize_v": False, "s_min": 70, "v_min": 50, "bs_min": 80, "bv_min": 40,
            "pad": 0.05, "consistency": False}          # pipeline thô, ngưỡng HSV Ngày 1 — để so sánh

BLUE_IDS = {33, 35, 38}


def consistent(d: dict, cfg: dict) -> bool:
    """Luật MÀU: biển xanh {33,35,38} phải đến từ mask xanh, các lớp còn lại từ mask đỏ.
    (Đã thử thêm luật HÌNH theo extent: bỏ, vì trên val extent tròn 0.43–0.68 và tam giác 0.68–0.83
    chồng lấn — mask thật thường khuyết — luật đó loại nhầm 91/736 dự đoán đúng.)"""
    return (d["class_id"] in BLUE_IDS) == (d["color"] == "blue")


def color_masks(rgb: np.ndarray, cfg: dict, hsv: np.ndarray | None = None) -> dict:
    """Như b2_color.red_mask / blue_mask nhưng ngưỡng S, V lấy từ cfg (mặc định = b2)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if hsv is None else hsv
    if cfg["equalize_v"]:
        hsv = hsv.copy()
        hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
    s, v, bs, bv = cfg["s_min"], cfg["v_min"], cfg["bs_min"], cfg["bv_min"]
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, s, v), (10, 255, 255)), cv2.inRange(hsv, (170, s, v), (179, 255, 255)))
    return {"red": red, "blue": cv2.inRange(hsv, (100, bs, bv), (130, 255, 255))}


# ===================================================================== tiện ích hình học
def iou(a, b) -> float:
    """IoU hai hộp (x1, y1, x2, y2), tọa độ pixel bao gồm cả hai đầu."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1 + 1) * max(0, iy2 - iy1 + 1)
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / float(area(a) + area(b) - inter)


def nms(dets: list[dict], thr: float) -> list[dict]:
    """Non-max suppression: giữ hộp điểm cao nhất, bỏ hộp chồng lấn IoU > thr."""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) <= thr for k in keep):
            keep.append(d)
    return keep


def square_crop(rgb: np.ndarray, box, pad: float) -> np.ndarray:
    """Cắt vùng vuông quanh tâm hộp, cạnh = max(w, h)·(1 + 2·pad); phần ra ngoài ảnh: phản xạ."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1 + 1, y2 - y1 + 1) * (1 + 2 * pad)
    a, b = int(round(cx - s / 2)), int(round(cy - s / 2))
    n = int(round(s))
    H, W = rgb.shape[:2]
    if a >= 0 and b >= 0 and a + n <= W and b + n <= H:          # nằm trọn trong ảnh: khỏi nới viền cả khung
        return rgb[b:b + n, a:a + n]
    p = n
    big = cv2.copyMakeBorder(rgb, p, p, p, p, cv2.BORDER_REFLECT)
    return big[b + p:b + p + n, a + p:a + p + n]


def shape_stats(contour) -> dict:
    """Đo hình dạng trên bao lồi ở độ phân giải gốc."""
    h = cv2.convexHull(contour)
    A, P = cv2.contourArea(h), cv2.arcLength(h, True)
    x, y, w, hh = cv2.boundingRect(h)
    v = len(cv2.approxPolyDP(h, 0.03 * P, True))
    return {"extent": A / max(w * hh, 1), "circularity": 4 * np.pi * A / max(P * P, 1e-9), "vertices": v}


# ===================================================================== bước 1–3: ứng viên
def candidates(rgb: np.ndarray, cfg: dict = CFG, hsv: np.ndarray | None = None) -> tuple[list[dict], dict]:
    """hsv: ảnh HSV tính sẵn (video quét nhiều lượt ngưỡng trên cùng một khung)."""
    H, W = rgb.shape[:2]
    k = (cfg.get("kernel") or max(cfg["k_min"], min(H, W) // 150)) | 1    # 3 cho ảnh ~340–645 px; "kernel" ép cố định
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    min_area = max(cfg["min_area_px"], cfg["min_area_frac"] * H * W)
    out, masks, rejected = [], {}, {"area": 0, "side": 0, "aspect": 0, "extent": 0}
    for color, m in color_masks(rgb, cfg, hsv).items():
        if k > 1:
            m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, se), cv2.MORPH_CLOSE, se, iterations=2)
        masks[color] = m
        grp = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=cfg["join"]) if cfg["join"] else m
        n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
        # diện tích = số pixel mask GỐC trong vùng (khi join thì vùng đã nở); loại mảnh vụn trước khi vào vòng lặp
        area = np.bincount(lab[m > 0], minlength=n) if cfg["join"] else st[:, cv2.CC_STAT_AREA].copy()
        area[0] = 0                                       # nhãn 0 = nền
        rejected["area"] += int(((area > 0) & (area < min_area)).sum())
        for i in np.flatnonzero((area > 0) & (area >= min_area)):
            x, y, w, h = st[i, :4]
            blob = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            if cfg["join"]:                               # hộp lấy trên pixel gốc, không lấy phần nở thêm
                blob[m[y:y + h, x:x + w] == 0] = 0
                dx, dy, w, h = cv2.boundingRect(blob)
                x, y, blob = x + dx, y + dy, blob[dy:dy + h, dx:dx + w].copy()
            if min(w, h) < cfg["min_side_px"]:
                rejected["side"] += 1
                continue
            if not cfg["aspect"][0] <= w / h <= cfg["aspect"][1]:
                rejected["aspect"] += 1
                continue
            cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            s = shape_stats(max(cs, key=cv2.contourArea))
            if not cfg["extent"][0] <= s["extent"] <= cfg["extent"][1]:
                rejected["extent"] += 1
                continue
            out.append({"box": (int(x), int(y), int(x + w - 1), int(y + h - 1)), "color": color, **s})
    return out, {"masks": masks, "rejected": rejected, "kernel": k}


# ===================================================================== bước 4: phân loại
OPEN_MODEL = MODEL_DIR / "cnn_fc_open16_best.pt"
OPEN16 = {"open16": OPEN_MODEL, "video": MODEL_DIR / "cnn_video16_best.pt",
          "video_lan1": MODEL_DIR / "cnn_video16_lan1.pt",
          "video_lan2": MODEL_DIR / "cnn_video16_lan2.pt"}          # các mô hình 15 lớp + 'khác'


class Classifier:
    """CNN ở chế độ eval, chuẩn hóa bằng mean/std của TẬP TRAIN.
    variant='fc' | 'gap': mô hình 15 lớp Ngày 5;  'open16': 15 lớp + lớp 'khác' (nhãn 15) -> từ chối;
    'video': như open16, học thêm ảnh nền khó + biển nhỏ/mờ (b6_video.py)."""

    def __init__(self, variant: str = "fc"):
        from b6_cnn import SignNet, channel_mean_std
        self.variant = variant
        if variant in OPEN16:
            ck = torch.load(OPEN16[variant], map_location="cpu")
            mean, std = ck["mean"], ck["std"]
            self.net = SignNet(n_cls=16, head="fc")
            self.net.load_state_dict(ck["state"])
        else:
            X, _, _, _ = load_subset()
            mean, std = channel_mean_std(X[load_splits()["train"]])
            self.net = SignNet(head=variant)
            self.net.load_state_dict(torch.load(MODEL_DIR / f"cnn_{variant}_best.pt", map_location="cpu"))
        self.n_cls = 16 if variant in OPEN16 else 15
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.net.eval()

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """crops RGB uint8 bất kỳ kích thước -> xác suất (N, 15 hoặc 16)."""
        if not crops:
            return np.zeros((0, self.n_cls), np.float32)
        x = torch.from_numpy(np.stack([resize_to(c, 48) for c in crops])).permute(0, 3, 1, 2).float() / 255
        return torch.softmax(self.net((x - self.mean) / self.std), 1).numpy()


class Ensemble:
    """Trung bình xác suất của nhiều mô hình 16 lớp."""

    def __init__(self, variants: list[str]):
        bad = [v for v in variants if v not in OPEN16]
        if bad:
            raise ValueError(f"Chỉ kết hợp được mô hình 16 lớp, không hợp lệ: {bad}")
        self.nets, self.n_cls = [Classifier(v) for v in variants], 16

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        crops = [resize_to(c, 48) for c in crops]
        return np.mean([n(crops) for n in self.nets], axis=0)


def make_classifier(model: str | list[str]):
    return Ensemble(model) if isinstance(model, list) else Classifier(model)


def detect(rgb: np.ndarray, clf: Classifier, cfg: dict = CFG) -> tuple[list[dict], dict]:
    cands, info = candidates(rgb, cfg)
    probs = clf([square_crop(rgb, c["box"], cfg["pad"]) for c in cands])
    dets = []
    for c, p in zip(cands, probs):
        lab = int(p.argmax())
        if lab == 15:                                   # lớp 'khác' của mô hình open16 -> từ chối
            dets.append({**c, "label": 15, "class_id": -1, "name": "khac", "score": float(p.max()),
                         "consistent": False, "other": True})
            continue
        d = {**c, "label": lab, "class_id": LABEL2ID[lab], "name": CLASSES[LABEL2ID[lab]][0], "score": float(p.max())}
        d["consistent"] = consistent(d, cfg)
        dets.append(d)
    info["all"] = dets
    keep = nms([d for d in dets if not d.get("other") and d["score"] >= cfg["conf"]
                and (d["consistent"] or not cfg["consistency"])],
               cfg["nms_iou"])
    return keep, info


def draw(rgb: np.ndarray, dets: list[dict], rejected: list[dict] | None = None) -> np.ndarray:
    out = rgb.copy()
    t = max(1, round(min(rgb.shape[:2]) / 250))
    for d in rejected or []:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (160, 160, 160), 1)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2 * t)
        txt = f"{d['name']} {d['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, t)
        yt = max(th + 2, y1 - 3)
        cv2.rectangle(out, (x1, yt - th - 2), (x1 + tw + 2, yt + 2), (0, 0, 0), -1)
        cv2.putText(out, txt, (x1 + 1, yt), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (255, 255, 255), t, cv2.LINE_AA)
    return out


# ===================================================================== đánh giá 1: GTSRB gốc (có ROI)
def gtsrb_raw_eval(clf: Classifier, cfg: dict = CFG, n: int | None = None,
                   part: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ảnh GTSRB GỐC (còn ~10% lề) của tập `part`: ROI trong file GT là hộp chuẩn để đo IoU."""
    meta = pd.read_csv(ROOT / "data" / "subset" / "meta.csv")
    te = load_splits()[part]
    if n:
        te = np.random.default_rng(0).choice(te, n, replace=False)
    roi = {}
    for cid in CLASS_IDS:
        gt = pd.read_csv(RAW_DIR / f"{cid:05d}" / f"GT-{cid:05d}.csv", sep=";")
        for _, r in gt.iterrows():
            roi[f"{cid:05d}/{r['Filename']}"] = (r["Roi.X1"], r["Roi.Y1"], r["Roi.X2"], r["Roi.Y2"])
    rows = []
    for i in te:
        f, lab = meta.at[i, "file"], int(meta.at[i, "label"])
        img = read_rgb(RAW_DIR / f)
        t0 = time.perf_counter()
        dets, info = detect(img, clf, cfg)
        ms = 1000 * (time.perf_counter() - t0)
        g = roi[f]
        cand_iou = max([iou(c["box"], g) for c in info["all"]], default=0.0)
        top = dets[0] if dets else None
        rows.append({"file": f, "label": lab, "group": meta.at[i, "group"], "w": img.shape[1], "h": img.shape[0],
                     "n_cand": len(info["all"]), "n_det": len(dets), "best_cand_iou": cand_iou,
                     "top_iou": iou(top["box"], g) if top else 0.0, "top_label": top["label"] if top else -1,
                     "top_score": top["score"] if top else 0.0, "ms": ms,
                     "crop_gt_correct": int(clf([g and img[g[1]:g[3] + 1, g[0]:g[2] + 1]])[0].argmax() == lab)})
    df = pd.DataFrame(rows)
    df["cand_hit"] = df["best_cand_iou"] >= 0.5
    df["e2e_correct"] = (df["top_iou"] >= 0.5) & (df["top_label"] == df["label"])
    summ = df.groupby("group").agg(n=("file", "size"), cand_recall_iou50=("cand_hit", "mean"),
                                   e2e_acc=("e2e_correct", "mean"), cls_on_gt_roi=("crop_gt_correct", "mean"),
                                   mean_cand=("n_cand", "mean"), mean_ms=("ms", "mean")).reset_index()
    allr = pd.DataFrame([{"group": "ALL", "n": len(df), "cand_recall_iou50": df["cand_hit"].mean(),
                          "e2e_acc": df["e2e_correct"].mean(), "cls_on_gt_roi": df["crop_gt_correct"].mean(),
                          "mean_cand": df["n_cand"].mean(), "mean_ms": df["ms"].mean()}])
    return df, pd.concat([allr, summ], ignore_index=True).round(4)


# ===================================================================== đánh giá 2: ảnh đường phố
def street_items() -> list[dict]:
    """Ảnh hợp lệ (street_NN.jpg) + ảnh không hợp lệ (chỉ biển ngoài 15 lớp) từ labels.csv."""
    lab = pd.read_csv(STREET_DIR / "labels.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    items = []
    for _, r in lab.iterrows():
        f = r["new_name"] if r["status"] == "da_duyet" else r["original"]
        p = STREET_DIR / f
        if not p.exists():
            continue
        toks = [t.strip().lower() for t in r["sign_ids"].replace(",", ";").split(";") if t.strip()]
        gt = {int(t) for t in toks if t.isdigit() and int(t) in CLASSES}
        items.append({"file": f, "path": p, "gt": gt, "n_out": toks.count("x"), "note": r["note"],
                      "in_set": r["status"] == "da_duyet"})
    return sorted(items, key=lambda d: (not d["in_set"], d["file"]))


def image_level(pred: set, gt: set) -> dict:
    return {"tp": len(pred & gt), "fp": len(pred - gt), "fn": len(gt - pred)}


def street_eval(clf: Classifier, cfg: dict = CFG):
    rows, vis = [], []
    for it in street_items():
        img = read_rgb(it["path"])
        t0 = time.perf_counter()
        dets, info = detect(img, clf, cfg)
        ms = 1000 * (time.perf_counter() - t0)
        pred = {d["class_id"] for d in dets}
        rows.append({"file": it["file"], "in_set": it["in_set"], "note": it["note"],
                     "gt": ";".join(CLASSES[c][0] for c in sorted(it["gt"])) or "(không có biển trong 15 lớp)",
                     "pred": "; ".join(f"{d['name']} {d['score']:.2f}" for d in dets) or "-",
                     "n_cand": len(info["all"]),
                     "all_cand": "; ".join(f"{d['name']} {d['score']:.2f} [{d['color']}, v={d['vertices']},"
                                           f" circ={d['circularity']:.2f}]" for d in info["all"]),
                     **image_level(pred, it["gt"]), "ms": round(ms, 1)})
        vis.append((it["file"], draw(img, dets, [d for d in info["all"] if d not in dets])))
    return pd.DataFrame(rows), vis


def threshold_sweep(clf: Classifier, thrs=(0.5, 0.7, 0.8, 0.9, 0.95, 0.99), cfg: dict = CFG) -> pd.DataFrame:
    items = street_items()
    cache = [(it, detect(read_rgb(it["path"]), clf, {**cfg, "conf": 0.0})[1]["all"]) for it in items]
    rows = []
    for t in thrs:
        tp = fp = fn = fp_out = 0
        for it, alld in cache:
            pred = {d["class_id"] for d in nms([d for d in alld if not d.get("other") and d["score"] >= t and
                                               (d["consistent"] or not cfg["consistency"])], cfg["nms_iou"])}
            s = image_level(pred, it["gt"])
            tp, fp, fn = tp + s["tp"], fp + s["fp"], fn + s["fn"]
            fp_out += s["fp"] if not it["in_set"] else 0
        rows.append({"conf_thr": t, "tp": tp, "fp": fp, "fn": fn, "fp_on_out_of_set_images": fp_out,
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})
    return pd.DataFrame(rows).round(3)


def figure_street(vis) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DET_DIR.mkdir(parents=True, exist_ok=True)
    for f, im in vis:
        cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tofile(str(DET_DIR / (Path(f).stem + ".jpg")))
    cols = 4
    rows = -(-len(vis) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for a, (f, im) in zip(axes.flat, vis):
        a.imshow(im)
        a.set_title(f, fontsize=8)
    fig.suptitle("Phát hiện + phân loại: hộp xanh = giữ lại (≥ ngưỡng), hộp xám = ứng viên bị loại", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_detect_street.png", dpi=110)
    plt.close(fig)


def figure_pipeline(clf: Classifier, file: str) -> None:
    """Từng bước pipeline trên 1 ảnh: gốc | mask đỏ | mask xanh | ứng viên | kết quả."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = read_rgb(STREET_DIR / file)
    dets, info = detect(img, clf)
    cand = img.copy()
    for d in info["all"]:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(cand, (x1, y1), (x2, y2), (255, 255, 0), 2)
    panels = [(img, "1. ảnh gốc"), (info["masks"]["red"], "2a. mask đỏ (open+close)"),
              (info["masks"]["blue"], "2b. mask xanh (open+close)"),
              (cand, f"3. {len(info['all'])} ứng viên sau lọc hình học"), (draw(img, dets), "4. CNN + ngưỡng + NMS")]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4))
    for a, (p, t) in zip(axes, panels):
        a.imshow(p, cmap="gray" if p.ndim == 2 else None)
        a.set_title(t, fontsize=10)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_detect_pipeline.png", dpi=120)
    plt.close(fig)


def pipeline_ablation(clf15: Classifier, clf16: Classifier | None) -> pd.DataFrame:
    """Cùng test GTSRB gốc + cùng 13 ảnh đường phố, ngưỡng 0.9."""
    rows = []
    runs = [("a) Ngày 1: HSV gốc, CNN 15 lớp", CFG_DAY1, clf15),
            ("b) ứng viên chỉnh trên val, CNN 15 lớp (CẤU HÌNH CUỐI)", CFG, clf15),
            ("c) b + luật màu nhất quán", {**CFG, "consistency": True}, clf15)]
    if clf16 is not None:
        runs.append(("d) b + CNN tập mở 16 lớp (thí nghiệm)", CFG, clf16))
    for name, cfg, clf in runs:
        _, s = gtsrb_raw_eval(clf, cfg)
        a = s[s["group"] == "ALL"].iloc[0]
        sw = threshold_sweep(clf, (0.9,), cfg).iloc[0]
        rows.append({"config": name, "gtsrb_test_cand_recall": a["cand_recall_iou50"], "gtsrb_test_e2e_acc": a["e2e_acc"],
                     "street_tp": sw["tp"], "street_fp": sw["fp"], "street_fn": sw["fn"],
                     "street_fp_on_out_of_set": sw["fp_on_out_of_set_images"],
                     "street_precision": sw["precision"], "street_recall": sw["recall"]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).round(4)


def tune_on_val(clf: Classifier) -> pd.DataFrame:
    """Chọn tham số trên ẢNH GỐC TẬP VAL (không đụng test). Các giá trị cuối trong CFG lấy từ bảng này."""
    base = {**CFG_DAY1, "conf": 0.9}
    sv = {"s_min": 50, "v_min": 30, "bs_min": 60, "bv_min": 30}
    variants = [
        ("thô (Ngày 1)", {}), ("join=1", {"join": 1}), ("join=2", {"join": 2}), ("cân bằng V", {"equalize_v": True}),
        ("nới S/V", sv), ("join=2 + nới S/V", {"join": 2, **sv}),
        ("join=2 + nới S/V + cân bằng V", {"join": 2, **sv, "equalize_v": True}),
    ] + [(f"join=2 + nới S/V + cân bằng V, pad={p:+.2f}", {"join": 2, **sv, "equalize_v": True, "pad": p})
         for p in (-0.15, -0.10, 0.0, 0.10)]
    rows = []
    for name, v in variants:
        _, s = gtsrb_raw_eval(clf, {**base, **v}, part="val")
        a = s[s["group"] == "ALL"].iloc[0]
        rows.append({"variant": name, "val_cand_recall_iou50": a["cand_recall_iou50"],
                     "val_e2e_acc@0.9": a["e2e_acc"], "mean_cand": a["mean_cand"]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).round(4)


# ===================================================================== main
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="chạy pipeline trên 1 ảnh")
    ap.add_argument("--conf", type=float, default=CFG["conf"])
    ap.add_argument("--model", choices=("open16", "fc", "gap"), default=None,
                    help="mặc định fc (chọn theo e2e trên val); open16 = thí nghiệm tập mở")
    ap.add_argument("--tune", action="store_true", help="chỉ chạy bảng chỉnh tham số trên val")
    a = ap.parse_args()
    cfg = {**CFG, "conf": a.conf}
    variant = a.model or "fc"
    if a.tune:
        tune_on_val(Classifier("fc")).to_csv(TAB_DIR / "detect_tuning_val.csv", index=False)
        return
    clf = Classifier(variant)
    print(f"Bộ phân loại: {variant}")
    if a.image:
        img = read_rgb(a.image)
        dets, info = detect(img, clf, cfg)
        DET_DIR.mkdir(parents=True, exist_ok=True)
        out = DET_DIR / (Path(a.image).stem + "_det.jpg")
        cv2.imencode(".jpg", cv2.cvtColor(draw(img, dets), cv2.COLOR_RGB2BGR))[1].tofile(str(out))
        for d in dets:
            print(f"{d['name']:22s} {d['score']:.3f} box={d['box']} màu={d['color']} đỉnh={d['vertices']}")
        print(f"-> {out}")
        return

    print("== GTSRB gốc (tập test, có ROI chuẩn)")
    per, summ = gtsrb_raw_eval(clf, cfg)
    per.to_csv(TAB_DIR / "detect_gtsrb_per_image.csv", index=False)
    summ.to_csv(TAB_DIR / "detect_gtsrb.csv", index=False)
    print(summ.to_string(index=False), "\n")

    print("== 13 ảnh đường phố")
    st, vis = street_eval(clf, cfg)
    st.to_csv(TAB_DIR / "detect_street.csv", index=False)
    print(st[["file", "gt", "pred", "n_cand", "tp", "fp", "fn", "ms"]].to_string(index=False), "\n")
    sw = threshold_sweep(clf)
    sw.to_csv(TAB_DIR / "detect_threshold.csv", index=False)
    print(sw.to_string(index=False))
    figure_street(vis)
    print("== So sánh cấu hình")
    ab = pipeline_ablation(clf if variant == "fc" else Classifier("fc"),
                           Classifier("open16") if OPEN_MODEL.exists() else None)
    ab.to_csv(TAB_DIR / "detect_ablation.csv", index=False)
    print(ab.to_string(index=False))
    figure_pipeline(clf, "street_06.jpg" if (STREET_DIR / "street_06.jpg").exists() else st["file"].iloc[0])


if __name__ == "__main__":
    main()
