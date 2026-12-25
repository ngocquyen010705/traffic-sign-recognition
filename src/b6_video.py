"""CNN 16 lớp cho VIDEO: 15 lớp biển + 'khác', học thêm ảnh NỀN khó và biển nhỏ/mờ.

Vì sao cần: CNN 15 lớp chỉ từng thấy ảnh biển báo cắt sát -> gặp mái ngói đỏ, xe đỏ, bảng quảng cáo vẫn trả
một trong 15 lớp với softmax ≈ 1. Lớp 'khác' ở đây gồm:
    (a) 28 lớp GTSRB ngoài tập con (như b6_openset.py)
    (b) ứng viên màu/hình của CHÍNH pipeline trên video_01 KHÔNG nằm trên biển đã gán nhãn (hard negatives)
    (c) ảnh bảng hiệu, bảng chỉ dẫn, mảng trơn GIẢ LẬP (signboard_images), vì video_01 có ít loại này
Ảnh biển tốc độ còn được chuyển một phần sang kiểu BẢNG LED (chữ sáng nền đen, viền đỏ/cam) vì video_01 có loại này.
Augmentation thêm: thu nhỏ còn 12–40 px rồi phóng lại, làm mờ, tỉ lệ 0.85–1.2 -> giống biển ở xa trong video.
video_02 và video_03 KHÔNG được dùng ở bất kỳ bước nào của file này.

Chạy:
    python src/b6_video.py --mine       # cắt hard negatives từ video_01 -> data/subset/video_neg.npz
    python src/b6_video.py              # huấn luyện -> data/models/cnn_video16_best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import ROOT, SEED, SUBSET_DIR, TAB_DIR, load_splits, load_subset, resize_to  # noqa: E402
from b6_cnn import MODEL_DIR, SignNet, channel_mean_std, predict, train_model  # noqa: E402
from b6_openset import OTHER, build_other  # noqa: E402

NEG_FILE = SUBSET_DIR / "video_neg.npz"
DEV_VIDEO = "video_01"
OTHER_WEIGHT = 0.3
N_BOARD = {"train": 2500, "val": 300}                      # số ảnh bảng hiệu giả lập
VAL_BLOCK = (95.0, 125.0)                                  # giây của video_01 dành cho val (không train)


def mine_negatives(every: int = 10, max_per_frame: int = 8) -> None:
    """Ứng viên không gần biển nào đã gán nhãn trong video phát triển -> ảnh 'khác'."""
    import cv2
    from detect import CFG, square_crop
    from video import center_size, frame_candidates, frames_of, load_config
    from video_eval import gt_at, load_gt
    rng, gt = np.random.default_rng(SEED), load_gt()[DEV_VIDEO]
    cfg = load_config(ROOT / "config" / "config.json")
    dcfg = {**CFG, **cfg["detect"]}
    (fps, *_), gen = frames_of(ROOT / "data" / "videos" / f"{DEV_VIDEO}.mp4")
    X, ts = [], []
    for i, bgr in enumerate(gen):
        if i % every:
            continue
        rgb, t = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), i / fps
        near = [gt_at(e, t) for e in gt if e["start"] - 3 <= t <= e["end"] + 3]
        keep = []
        for c in frame_candidates(rgb, cfg):
            x, y, s = center_size(c["box"])
            if s >= 14 and all(np.hypot(x - a, y - b) > 2.5 * max(z, 25) for a, b, z in near):
                keep.append(c["box"])
        for j in rng.permutation(len(keep))[:max_per_frame]:
            X.append(resize_to(square_crop(rgb, keep[j], dcfg["pad"] + rng.uniform(-0.05, 0.15)), 48))
            ts.append(t)
    np.savez_compressed(NEG_FILE, X=np.stack(X).astype(np.uint8), t=np.array(ts))
    print(f"{len(X)} ảnh nền khó từ {DEV_VIDEO} -> {NEG_FILE.name}")


def led_style(X: np.ndarray, rng) -> np.ndarray:
    """Ảnh biển tốc độ (N,48,48,3) -> kiểu bảng LED: đảo sáng/tối phần xám (nền trắng -> đen, chữ đen -> trắng),
    giữ viền đỏ và làm rực lên; nửa số ảnh đổi viền sang cam (LED bị cháy sáng trong video)."""
    import cv2
    yy, xx = np.mgrid[:X.shape[1], :X.shape[2]] - (X.shape[1] - 1) / 2
    inside, out = np.hypot(xx, yy) <= 0.47 * X.shape[1], []                # ngoài viền tròn: mặt bảng LED màu đen
    for im in X:
        h = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        H, S, V = h[..., 0].astype(int), h[..., 1].astype(float), h[..., 2].astype(float)
        red = ((H <= 12) | (H >= 165)) & (S > 70)
        red = cv2.GaussianBlur(red.astype(np.float32), (3, 3), 0)
        lo, hi = np.percentile(V, [5, 95])
        inv = 255 * np.clip((hi - V) / max(hi - lo, 1), 0, 1) ** 1.5
        inv = np.where(inside, inv, 25)
        ring = np.array([255, rng.integers(120, 200), 60] if rng.random() < 0.5 else [240, 50, 45], np.float32)
        out.append(inv[..., None] * (1 - red[..., None]) + ring * red[..., None])
    return np.clip(np.stack(out), 0, 255).astype(np.uint8)


def signboard_images(n: int, rng) -> np.ndarray:
    """n ảnh 48×48 GIẢ LẬP vật dễ nhầm, nhãn 'khác': bảng hiệu/bảng chỉ dẫn đỏ, xanh, trắng có chữ, mũi tên hoặc khối
    màu, và mảng trơn (trời, tường, mặt đường). Không vẽ đĩa tròn, tam giác, bát giác trọn vẹn để không giống biển thật."""
    import cv2
    pal = {"do": (200, 30, 35), "xanh": (25, 75, 170), "trang": (235, 235, 230), "vang": (235, 200, 40), "den": (30, 30, 35)}
    fonts, out = (0, 2, 3, 4), []
    for _ in range(n):
        jit = lambda c: tuple(int(v) for v in np.clip(np.array(pal[c]) + rng.integers(-30, 31, 3), 0, 255))
        if rng.random() < 0.2:                                             # mảng trơn có độ chuyển sáng
            a, b = rng.integers(60, 230, 3), rng.integers(-40, 41, 3)
            im = (a + np.linspace(0, 1, 96)[:, None, None] * b) * np.ones((96, 96, 1))
        else:
            bg = str(rng.choice(["do", "xanh", "trang"], p=[0.35, 0.4, 0.25]))
            fg = str(rng.choice(["do", "xanh"])) if bg == "trang" else str(rng.choice(["trang", "vang", "den"], p=[0.8, 0.1, 0.1]))
            im = np.full((96, 96, 3), rng.integers(40, 220, 3), np.uint8)
            x0, y0, x1, y1 = rng.integers(0, 14), rng.integers(0, 14), rng.integers(82, 96), rng.integers(82, 96)
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), jit(bg), -1)
            col, kind = jit(fg), rng.random()
            if kind < 0.55:                                                # chữ: 1 ký tự lớn hoặc một dòng chữ
                k = 1 if rng.random() < 0.5 else int(rng.integers(2, 6))
                txt = "".join(rng.choice(list("ABCDEFGHIKLMNPRSTUWZ"), k))
                f, th = int(rng.choice(fonts)), int(rng.integers(3, 11))
                (w, h), _ = cv2.getTextSize(txt, f, 1.0, th)
                sc = min(rng.uniform(55, 85) / w, rng.uniform(40, 70) / h)
                (w, h), _ = cv2.getTextSize(txt, f, sc, th)
                cv2.putText(im, txt, (48 - w // 2, 48 + h // 2), f, sc, col, th, cv2.LINE_AA)
            elif kind < 0.8:                                               # mũi tên khối
                q, w, m = int(rng.integers(26, 40)), int(rng.integers(7, 14)), int(rng.integers(18, 30))
                P = np.array([(-w, q), (-w, 0), (-m, 0), (0, -q), (m, 0), (w, 0), (w, q)], float)
                t = np.pi / 2 * rng.integers(0, 4)
                P = P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) + 48
                cv2.fillPoly(im, [np.round(P).astype(np.int32)], col, cv2.LINE_AA)
            else:                                                          # vài khối chữ nhật
                for _ in range(rng.integers(1, 4)):
                    a, b = rng.integers(5, 70, 2)
                    cv2.rectangle(im, (int(a), int(b)), (int(a + rng.integers(10, 60)), int(b + rng.integers(6, 30))), col, -1)
        im = np.clip(im * rng.uniform(0.5, 1.1) + rng.normal(0, rng.uniform(0, 8), (96, 96, 3)), 0, 255).astype(np.uint8)
        out.append(cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """x: (N,3,48,48) float trong [0,1]. Mỗi ảnh một phép biến đổi riêng, tính theo lô bằng grid_sample."""
    n, F = len(x), torch.nn.functional
    u = lambda lo, hi: torch.empty(n).uniform_(lo, hi)
    r, s = torch.deg2rad(u(-10, 10)), 1 / u(0.85, 1.2)
    th = torch.stack([torch.stack([s * r.cos(), -s * r.sin(), u(-0.2, 0.2)], 1),      # ±0.2 tọa độ chuẩn = ±10% cạnh
                      torch.stack([s * r.sin(), s * r.cos(), u(-0.2, 0.2)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    c = lambda lo, hi: u(lo, hi).view(n, 1, 1, 1)
    x = x * c(0.6, 1.4)                                                              # sáng
    x = (x - x.mean((1, 2, 3), keepdim=True)) * c(0.6, 1.4) + x.mean((1, 2, 3), keepdim=True)   # tương phản
    g = x.mean(1, keepdim=True)
    x = ((x - g) * c(0.7, 1.3) + g).clamp(0, 1)                                      # độ bão hòa
    out = x.clone()                                                                  # biển ở xa: nửa số ảnh bị thu nhỏ
    size = torch.where(torch.rand(n) < 0.5, 48, torch.randint(3, 11, (n,)) * 4)      # 12, 16, …, 40 px
    for k in size.unique().tolist():
        if k < 48:
            m = size == k
            z = F.interpolate(x[m], size=(k, k), mode="bilinear", antialias=True)
            out[m] = F.interpolate(z, size=(48, 48), mode="bilinear").clamp(0, 1)
    return out


class Loader:
    """Bộ nạp theo lô: trộn thứ tự + tăng cường (chỉ khi train) + chuẩn hóa."""

    def __init__(self, X, y, mean, std, augment: bool, batch: int = 64):
        self.x = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
        self.y, self.aug, self.b = torch.from_numpy(y.astype(np.int64)), augment, batch
        self.m, self.s = torch.tensor(mean).view(1, 3, 1, 1).float(), torch.tensor(std).view(1, 3, 1, 1).float()

    def __iter__(self):
        idx = torch.randperm(len(self.y)) if self.aug else torch.arange(len(self.y))
        for i in idx.split(self.b):
            x = self.x[i].float() / 255
            yield ((augment_batch(x) if self.aug else x) - self.m) / self.s, self.y[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--epochs", type=int, default=18)
    a = ap.parse_args()
    if a.mine:
        return mine_negatives()
    if not NEG_FILE.exists():
        sys.exit("LỖI: chưa có ảnh nền khó — chạy: python src/b6_video.py --mine")
    torch.manual_seed(SEED)
    X, y, _, _ = load_subset()
    sp = load_splits()
    Xo, cid_o, spo = build_other()
    rng = np.random.default_rng(SEED)
    d = np.load(NEG_FILE)
    val = (d["t"] >= VAL_BLOCK[0]) & (d["t"] < VAL_BLOCK[1])
    Xn = {"train": d["X"][~val], "val": d["X"][val]}
    print(f"nền khó: train {len(Xn['train'])}, val {len(Xn['val'])}")

    def part(k):
        i = sp[k][y[sp[k]] <= 4]                                   # nhãn 0..4 = tốc độ 20/30/50/70/80
        i = rng.choice(i, len(i) // 4, replace=False)
        o = spo[k][np.isin(cid_o[spo[k]], (3, 7, 8))]              # tốc độ 60/100/120 kiểu LED vẫn là 'khác'
        neg = np.concatenate([Xo[spo[k]], Xn[k], led_style(Xo[o], rng),
                              signboard_images(N_BOARD[k], rng)])
        return (np.concatenate([X[sp[k]], led_style(X[i], rng), neg]),
                np.concatenate([y[sp[k]], y[i], np.full(len(neg), OTHER)]))
    (Xtr, ytr), (Xva, yva) = part("train"), part("val")
    mean, std = channel_mean_std(Xtr)
    mk = lambda Xa, ya, aug: Loader(Xa, ya, mean, std, aug)
    w = torch.ones(16)                                    # 'khác' đông gấp ~20 lần một lớp biển -> giảm trọng số,
    w[OTHER] = OTHER_WEIGHT                                # nếu không biển thật bị hút về 'khác'
    model = SignNet(n_cls=16, head="fc")
    hist, sec = train_model(model, mk(Xtr, ytr, True), mk(Xva, yva, False), yva, a.epochs, 1e-3, 6, weight=w,
                            log=lambda s: print(s, flush=True))
    hist.to_csv(TAB_DIR / "curves_cnn_video16.csv", index=False)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, MODEL_DIR / "cnn_video16_best.pt")
    te = sp["test"]
    p15, _ = predict(model, mk(X[te], y[te], False))
    po, _ = predict(model, mk(Xo[spo["test"]], np.full(len(spo["test"]), OTHER), False))
    pn, _ = predict(model, mk(Xn["val"], np.full(len(Xn["val"]), OTHER), False))
    r = pd.DataFrame([{"model": "cnn_video16", "test15_acc": (p15 == y[te]).mean(),
                       "other_test_rejected": (po == OTHER).mean(), "neg_val_rejected": (pn == OTHER).mean(),
                       "train_s": round(sec, 1), "epochs_run": len(hist), "n_neg_train": len(Xn["train"])}]).round(4)
    r.to_csv(TAB_DIR / "video_model.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
