"""Bài 1 / 1B — Dữ liệu: lọc 15 lớp GTSRB, cắt ROI, resize 48x48, lưu .npy.

QUY ƯỚC TOÀN REPO: mọi ảnh trong bộ nhớ đều là RGB, uint8, shape (H, W, 3).
OpenCV đọc ra BGR -> ta đổi sang RGB NGAY trong `read_rgb`, và chỉ ở đó.

Chạy:
    python src/b1_data.py            # tạo data/subset/*.npy + figure + bảng
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "GTSRB" / "Final_Training" / "Images"
SUBSET_DIR = ROOT / "data" / "subset"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

IMG_SIZE = 48
MAX_PER_CLASS = 500
SEED = 42

# 15 lớp chọn có chủ đích: class_id gốc GTSRB -> (tên, nhóm)
CLASSES: dict[int, tuple[str, str]] = {
    # 5 biển tròn viền đỏ — giới hạn tốc độ (rất dễ lẫn nhau)
    0: ("Toc do 20", "red_circle"),
    1: ("Toc do 30", "red_circle"),
    2: ("Toc do 50", "red_circle"),
    4: ("Toc do 70", "red_circle"),
    5: ("Toc do 80", "red_circle"),
    # 4 biển tam giác cảnh báo
    11: ("Uu tien giao lo ke", "triangle"),
    18: ("Nguy hiem khac", "triangle"),
    25: ("Cong truong", "triangle"),
    31: ("Thu hoang", "triangle"),
    # 3 biển tròn xanh hiệu lệnh
    33: ("Re phai phia truoc", "blue_circle"),
    35: ("Chi di thang", "blue_circle"),
    38: ("Di ben phai", "blue_circle"),
    # 3 biển hình đặc biệt
    13: ("Nhuong duong", "special"),     # tam giác ngược
    14: ("STOP", "special"),             # bát giác
    17: ("Cam di nguoc chieu", "special"),
}
CLASS_IDS = sorted(CLASSES)                      # thứ tự cố định -> nhãn 0..14
ID2LABEL = {cid: i for i, cid in enumerate(CLASS_IDS)}


def read_rgb(path: str | Path) -> np.ndarray:
    """Đọc ảnh -> RGB uint8. Dùng imdecode để chịu được đường dẫn Unicode trên Windows."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # BGR -> RGB, đúng một chỗ duy nhất


def write_rgb(path: str | Path, rgb: np.ndarray) -> None:
    """Ghi ảnh RGB (đổi lại BGR cho OpenCV)."""
    ok, buf = cv2.imencode(Path(path).suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"Không ghi được: {path}")
    buf.tofile(str(path))


def resize_to(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Thu nhỏ dùng INTER_AREA (chống răng cưa), phóng to dùng INTER_CUBIC."""
    interp = cv2.INTER_AREA if min(img.shape[:2]) >= size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def build_subset(raw_dir: Path = RAW_DIR, max_per_class: int = MAX_PER_CLASS,
                 size: int = IMG_SIZE, seed: int = SEED, crop_roi: bool = True):
    """Trả về X (N,size,size,3) uint8 RGB, y (N,) nhãn 0..14, meta DataFrame."""
    rng = np.random.default_rng(seed)
    X, rows = [], []
    for cid in CLASS_IDS:
        cdir = raw_dir / f"{cid:05d}"
        gt = pd.read_csv(cdir / f"GT-{cid:05d}.csv", sep=";")
        n = min(max_per_class, len(gt))
        pick = np.sort(rng.choice(len(gt), size=n, replace=False))
        for _, r in gt.iloc[pick].iterrows():
            img = read_rgb(cdir / r["Filename"])
            if crop_roi:   # GTSRB có viền ~10% quanh biển; ROI cho trong file GT
                img = img[r["Roi.Y1"]:r["Roi.Y2"] + 1, r["Roi.X1"]:r["Roi.X2"] + 1]
            X.append(resize_to(img, size))
            track = int(r["Filename"].split("_")[0])   # 00012_00029.ppm -> track 12
            rows.append({"file": f"{cid:05d}/{r['Filename']}", "class_id": cid,
                         "label": ID2LABEL[cid], "name": CLASSES[cid][0],
                         "group": CLASSES[cid][1], "track": cid * 1000 + track,
                         "orig_w": int(r["Width"]), "orig_h": int(r["Height"])})
    meta = pd.DataFrame(rows)
    return np.stack(X).astype(np.uint8), meta["label"].to_numpy(np.int64), meta


def track_split(meta: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Chia train/test THEO TRACK, trong từng lớp.

    Mỗi track GTSRB = ~30 khung hình của CÙNG MỘT biển thật. Chia ngẫu nhiên theo ảnh
    thì ảnh gần như trùng nhau rơi vào cả train lẫn test -> accuracy bị thổi phồng.
    """
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in meta.groupby("label"):
        tracks = g["track"].unique()
        rng.shuffle(tracks)
        target, acc, chosen = test_size * len(g), 0, []
        for t in tracks:                      # gom track tới khi đủ ~20% số ảnh lớp
            if acc >= target:
                break
            chosen.append(t)
            acc += (g["track"] == t).sum()
        test_idx.extend(g.index[g["track"].isin(chosen)])
    test_idx = np.sort(np.array(test_idx))
    train_idx = np.setdiff1d(np.arange(len(meta)), test_idx)
    return train_idx, test_idx


def make_splits(subset_dir: Path = SUBSET_DIR, val_size: float = 0.15, seed: int = SEED) -> dict:
    """Ngày 4: train / val / test, TẤT CẢ theo track.
    - test: GIỮ NGUYÊN test của split.npz (Ngày 1) -> mọi con số Ngày 1–3 vẫn so được.
    - val : tách ~15% số ảnh train của từng lớp, theo track (dùng cho GridSearch/early stopping).
    Chia theo từng lớp (không GroupShuffleSplit toàn cục) vì lớp 'Tốc độ 20' chỉ có 7 track:
    chia toàn cục có thể để lớp đó không có track nào trong test."""
    import json
    meta = pd.read_csv(subset_dir / "meta.csv")
    sp = np.load(subset_dir / "split.npz")
    test_idx, tr_all = sp["test_idx"], sp["train_idx"]
    sub = meta.loc[tr_all]
    _, v_idx = track_split(sub.reset_index(drop=True), test_size=val_size, seed=seed + 1)
    val_idx = np.sort(tr_all[v_idx])
    train_idx = np.setdiff1d(tr_all, val_idx)
    tracks = lambda idx: sorted(int(t) for t in meta.loc[idx, "track"].unique())
    info = {
        "method": "chia theo track (group = class_id*1000 + track GTSRB), trong từng lớp",
        "seed": seed, "test_from": "split.npz (Ngày 1), không đổi",
        "val_size_of_train": val_size,
        "n": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "n_tracks": {"train": len(tracks(train_idx)), "val": len(tracks(val_idx)), "test": len(tracks(test_idx))},
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(), "test_idx": test_idx.tolist(),
        "train_tracks": tracks(train_idx), "val_tracks": tracks(val_idx), "test_tracks": tracks(test_idx),
    }
    (subset_dir / "splits.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def load_splits(subset_dir: Path = SUBSET_DIR) -> dict:
    """{'train','val','test'} -> mảng chỉ số. Ngày 4 và Ngày 5 BẮT BUỘC dùng hàm này."""
    import json
    p = subset_dir / "splits.json"
    if not p.exists():
        make_splits(subset_dir)
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: np.array(d[f"{k}_idx"]) for k in ("train", "val", "test")}


def load_subset(subset_dir: Path = SUBSET_DIR):
    """Nạp nhanh (<1s): X, y, split dict, meta."""
    X = np.load(subset_dir / "X.npy")
    y = np.load(subset_dir / "y.npy")
    sp = np.load(subset_dir / "split.npz")
    meta = pd.read_csv(subset_dir / "meta.csv")
    return X, y, {"train": sp["train_idx"], "test": sp["test_idx"]}, meta


def plot_class_dist(meta: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"red_circle": "#d62728", "triangle": "#ff7f0e",
              "blue_circle": "#1f77b4", "special": "#7f7f7f"}
    cnt = meta.groupby(["label", "name", "group"]).size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(cnt["label"], cnt["n"], color=[colors[g] for g in cnt["group"]])
    ax.set_xticks(cnt["label"], [f"{l}:{n}" for l, n in zip(cnt["label"], cnt["name"])],
                  rotation=45, ha="right", fontsize=8)
    for x, n in zip(cnt["label"], cnt["n"]):
        ax.text(x, n + 5, str(n), ha="center", fontsize=8)
    ax.set_ylabel("Số ảnh")
    ax.set_title(f"Phân bố lớp — tập con 15 lớp GTSRB (N={len(meta)})")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_class_samples(X: np.ndarray, meta: pd.DataFrame, out: Path, n: int = 8) -> None:
    """Lưới 15 hàng × n ảnh ngẫu nhiên mỗi lớp — để kiểm tra bằng mắt id GTSRB đúng biển."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(CLASS_IDS), n, figsize=(n * 0.9 + 2.2, len(CLASS_IDS) * 0.9))
    for r, cid in enumerate(CLASS_IDS):
        idx = rng.choice(meta.index[meta["class_id"] == cid], n, replace=False)
        for c, i in enumerate(idx):
            axes[r, c].imshow(X[i])
            axes[r, c].axis("off")
        axes[r, 0].text(-6, 24, f"{ID2LABEL[cid]} | id {cid} | {CLASSES[cid][0]}",
                        ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.01, wspace=0.05, hspace=0.05)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    for d in (SUBSET_DIR, FIG_DIR, TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y, meta = build_subset()
    train_idx, test_idx = track_split(meta)
    np.save(SUBSET_DIR / "X.npy", X)
    np.save(SUBSET_DIR / "y.npy", y)
    np.save(SUBSET_DIR / "groups.npy", meta["track"].to_numpy())
    np.savez(SUBSET_DIR / "split.npz", train_idx=train_idx, test_idx=test_idx)
    meta.to_csv(SUBSET_DIR / "meta.csv", index_label="idx")
    pd.DataFrame([{"label": ID2LABEL[c], "class_id": c, "name": n, "group": g}
                  for c, (n, g) in CLASSES.items()]).sort_values("label") \
        .to_csv(SUBSET_DIR / "classes.csv", index=False)

    dist = meta.groupby(["label", "class_id", "name", "group"]).agg(
        n=("file", "size"), n_tracks=("track", "nunique")).reset_index()
    dist["n_train"] = np.bincount(y[train_idx], minlength=15)
    dist["n_test"] = np.bincount(y[test_idx], minlength=15)
    dist.to_csv(TAB_DIR / "class_dist.csv", index=False)
    plot_class_dist(meta, FIG_DIR / "fig_class_dist.png")
    plot_class_samples(X, meta, FIG_DIR / "fig_class_samples.png")

    print(f"X {X.shape} {X.dtype}, y {y.shape}; train {len(train_idx)} / test {len(test_idx)}"
          f"; build {time.time() - t0:.1f}s")
    t0 = time.time()
    load_subset()
    print(f"load_subset: {time.time() - t0:.3f}s")


if __name__ == "__main__":
    main()
