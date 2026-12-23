"""Bài 6 — Mạng nơ-ron và CNN (PyTorch, CPU).

- Dùng ĐÚNG splits.json của Ngày 4 (train/val/test theo track) -> so sánh thẳng với SVM.
- Augmentation CHỈ cho train: xoay ±15°, dịch 10%, độ sáng/tương phản ±30%. KHÔNG lật ngang
  ('Đi bên phải' lật thành 'đi bên trái' = tự tạo nhãn sai).
- Chuẩn hóa bằng mean/std tính trên TẬP TRAIN của mình (không dùng số ImageNet).
- Hai biến thể: head 'fc' (Flatten -> FC 4608->256 -> FC 256->15) và 'gap' (Global Average Pooling -> FC 128->15).
- Đánh giá: model.eval() + torch.no_grad().

Chạy:
    python src/b6_cnn.py               # train 2 CNN + MLP, ghi results.csv, cnn_params.csv, tradeoff.csv, hình
    python src/b6_cnn.py --epochs 2    # chạy thử nhanh
"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import FIG_DIR, SEED, SUBSET_DIR, TAB_DIR, load_splits, load_subset  # noqa: E402
from evaluate import append_result, metrics, save_confusion  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "models"
RESULTS = TAB_DIR / "results.csv"
torch.set_num_threads(os.cpu_count() or 4)


# ===================================================================== dữ liệu
def channel_mean_std(X_train: np.ndarray) -> tuple[list[float], list[float]]:
    """mean/std từng kênh RGB trên [0,1], CHỈ tính trên ảnh train."""
    f = X_train.reshape(-1, 3).astype(np.float64) / 255.0
    return f.mean(0).tolist(), f.std(0).tolist()


def train_augment() -> T.Compose:
    # KHÔNG có RandomHorizontalFlip
    return T.Compose([T.RandomAffine(degrees=15, translate=(0.1, 0.1)),
                      T.ColorJitter(brightness=0.3, contrast=0.3)])


class SignDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, mean, std, augment: bool = False):
        self.x = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()     # N,3,48,48 uint8
        self.y = torch.from_numpy(y.astype(np.int64))
        self.aug = train_augment() if augment else None
        self.norm = T.Normalize(mean, std)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.aug is not None:
            img = self.aug(img)                                           # trên uint8
        return self.norm(img.float() / 255.0), self.y[i]


# ===================================================================== mô hình
def block(ci: int, co: int, n: int = 2) -> list[nn.Module]:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [nn.Conv2d(ci if i == 0 else co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    layers.append(nn.MaxPool2d(2))                                        # 48 -> 24 -> 12 -> 6
    return layers


class SignNet(nn.Module):
    def __init__(self, n_cls: int = 15, head: str = "fc"):
        super().__init__()
        self.features = nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128, n=1))
        if head == "fc":
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 6 * 6, 256),
                                      nn.ReLU(inplace=True), nn.Linear(256, n_cls))
        elif head == "gap":
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                      nn.Linear(128, n_cls))
        else:
            raise ValueError(head)

    def forward(self, x):
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_table(model: nn.Module, variant: str) -> pd.DataFrame:
    """Số tham số TÍNH TAY theo công thức vs số đếm từ PyTorch, từng tầng."""
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            ci, co, k = m.in_channels, m.out_channels, m.kernel_size[0]
            f, hand = f"{co}×{ci}×{k}×{k} + {co}", co * ci * k * k + co
        elif isinstance(m, nn.BatchNorm2d):
            f, hand = f"2×{m.num_features} (γ, β)", 2 * m.num_features
        elif isinstance(m, nn.Linear):
            f, hand = f"{m.in_features}×{m.out_features} + {m.out_features}", m.in_features * m.out_features + m.out_features
        else:
            continue
        rows.append({"variant": variant, "layer": name, "type": type(m).__name__, "cong_thuc": f,
                     "tinh_tay": hand, "pytorch": sum(p.numel() for p in m.parameters())})
    df = pd.DataFrame(rows)
    total = {"variant": variant, "layer": "TỔNG", "type": "", "cong_thuc": "",
             "tinh_tay": int(df["tinh_tay"].sum()), "pytorch": n_params(model)}
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


# ===================================================================== train / eval
@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, float]:
    model.eval()                                   # BatchNorm dùng thống kê đã học, Dropout tắt
    preds, loss_sum, n = [], 0.0, 0
    lossf = nn.CrossEntropyLoss(reduction="sum")
    for xb, yb in loader:
        out = model(xb)
        loss_sum += lossf(out, yb).item()
        n += len(yb)
        preds.append(out.argmax(1).numpy())
    return np.concatenate(preds), loss_sum / n


def train_model(model, dl_train, dl_val, y_val, epochs=25, lr=1e-3, patience=5, log=print, weight=None):
    """Adam + early stopping theo val loss: dừng nếu `patience` epoch liền không cải thiện,
    trả trạng thái (trọng số) của epoch có val loss nhỏ nhất."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss(weight=weight)
    hist, best, best_state, wait = [], np.inf, None, 0
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for xb, yb in dl_train:
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            tn += len(yb)
        pv, vl = predict(model, dl_val)
        va = float((pv == y_val).mean())
        hist.append({"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vl, "val_acc": va,
                     "sec": time.time() - t0})
        log(f"    epoch {ep:2d}  train loss {tl / tn:.4f} acc {tc / tn:.4f} | val loss {vl:.4f} acc {va:.4f}"
            f"  ({time.time() - t0:.1f}s)")
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                log(f"    early stopping ở epoch {ep} (val loss tốt nhất {best:.4f})")
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(hist), time.time() - t_start


def time_single_image(fn, n: int = 200) -> float:
    """ms / ảnh, suy luận từng ảnh một (batch = 1), bỏ 10 lần đầu để làm nóng."""
    for _ in range(10):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return 1000 * (time.perf_counter() - t0) / n


# ===================================================================== hình
def figure_augment(X_train, mean, std) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = SignDataset(X_train, np.zeros(len(X_train)), mean, std, augment=True)
    torch.manual_seed(0)
    idx = np.random.default_rng(0).choice(len(X_train), 4, replace=False)
    m, s = torch.tensor(mean)[:, None, None], torch.tensor(std)[:, None, None]
    fig, axes = plt.subplots(4, 5, figsize=(8, 6.8))
    for r, i in enumerate(idx):
        axes[r, 0].imshow(X_train[i])
        axes[r, 0].set_title("gốc", fontsize=8)
        for c in range(1, 5):
            img = (ds[i][0] * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
            axes[r, c].imshow(img)
            axes[r, c].set_title(f"aug {c}", fontsize=8)
    for a in axes.flat:
        a.axis("off")
    fig.suptitle("Augmentation: xoay ±15°, dịch 10%, sáng/tương phản ±30% — không lật ngang", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_augment.png", dpi=140)
    plt.close(fig)


def figure_curves(hists: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (name, h), c in zip(hists.items(), ("tab:blue", "tab:orange")):
        be = int(h.loc[h["val_loss"].idxmin(), "epoch"])
        for ax, k in zip(axes, ("loss", "acc")):
            ax.plot(h["epoch"], h[f"train_{k}"], "--", color=c, label=f"{name} train")
            ax.plot(h["epoch"], h[f"val_{k}"], "-", color=c, label=f"{name} val")
            ax.axvline(be, color=c, lw=0.8, ls=":")
    axes[0].set_title("Loss (đường chấm: epoch có val loss nhỏ nhất)")
    axes[1].set_title("Accuracy")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_curves.png", dpi=140)
    plt.close(fig)


# ===================================================================== MLP + đánh đổi
def run_mlp(y, sp) -> dict:
    """MLP 1 tầng ẩn (256 ReLU) trên HOG — cầu nối Bài 5 -> Bài 6."""
    from sklearn.neural_network import MLPClassifier
    from b5_classic import fit_eval, load_feature_set, pipe
    F = load_feature_set("hog")
    m = pipe(MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=300, random_state=SEED))
    r = fit_eval(m, F, y, sp)
    r.pop("_pred")
    append_result(RESULTS, {"experiment": "mlp256__hog", "day": 5, "features": "hog", "dim": F.shape[1],
                            "classifier": "mlp 1 tầng ẩn 256", "scaler": True, **r})
    return {"model": m, **r}


def tradeoff_table(X, y, sp, cnns: dict, mlp: dict) -> pd.DataFrame:
    """Đánh đổi: độ chính xác / thời gian suy luận 1 ảnh (gồm cả trích đặc trưng) / kích thước."""
    import joblib
    from b4_features import FEATURES
    from b5_classic import FEATURE_SETS
    res = pd.read_csv(RESULTS).set_index("experiment")
    x0 = X[sp["test"][0]]
    rows = []
    svm_path = MODEL_DIR / "svm_best.joblib"
    if svm_path.exists():
        bundle = joblib.load(svm_path)
        svm, fs = bundle["model"], bundle["features"]
        feat = lambda: np.hstack([FEATURES[n](x0) for n in FEATURE_SETS[fs]])[None]
        exp = f"svm_rbf_tuned__{fs}"
        rows.append({"model": exp, "accuracy": res.loc[exp, "accuracy"], "macro_f1": res.loc[exp, "macro_f1"],
                     "n_params_or_SV": int(svm[-1].support_vectors_.size),
                     "size_kb": round(svm_path.stat().st_size / 1024, 1),
                     "infer_ms_per_img": round(time_single_image(lambda: svm.predict(feat())), 3),
                     "feature_ms_per_img": round(time_single_image(feat), 3),
                     "train_s": res.loc[exp, "fit_s"]})
    hog = lambda: FEATURES["hog"](x0)[None]
    rows.append({"model": "mlp256__hog", "accuracy": mlp["accuracy"], "macro_f1": mlp["macro_f1"],
                 "n_params_or_SV": int(sum(w.size for w in mlp["model"][-1].coefs_) +
                                       sum(b.size for b in mlp["model"][-1].intercepts_)),
                 "size_kb": mlp["model_kb"],
                 "infer_ms_per_img": round(time_single_image(lambda: mlp["model"].predict(hog())), 3),
                 "feature_ms_per_img": round(time_single_image(hog), 3), "train_s": mlp["fit_s"]})
    for name, (model, path, r, train_s, mean, std) in cnns.items():
        model.eval()
        xb = T.Normalize(mean, std)(torch.from_numpy(x0).permute(2, 0, 1).float()[None] / 255.0)
        with torch.no_grad():
            ms = time_single_image(lambda: model(xb))
        rows.append({"model": name, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     "n_params_or_SV": n_params(model), "size_kb": round(path.stat().st_size / 1024, 1),
                     "infer_ms_per_img": round(ms, 3), "feature_ms_per_img": 0.0, "train_s": round(train_s, 1)})
    df = pd.DataFrame(rows)
    df["total_ms_per_img"] = (df["infer_ms_per_img"] + df["feature_ms_per_img"]).round(3)
    return df


# ===================================================================== main
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, y, _, meta = load_subset()
    sp = load_splits()                                       # ĐÚNG cách chia của Ngày 4
    mean, std = channel_mean_std(X[sp["train"]])
    print(f"mean/std train (RGB): {np.round(mean, 4)} / {np.round(std, 4)}")
    names = pd.read_csv(SUBSET_DIR / "classes.csv")["name"].tolist()

    pt = pd.concat([param_table(SignNet(head=h), h) for h in ("fc", "gap")], ignore_index=True)
    pt["khop"] = pt["tinh_tay"] == pt["pytorch"]
    pt.to_csv(TAB_DIR / "cnn_params.csv", index=False)
    print(pt.to_string(index=False))
    figure_augment(X[sp["train"]], mean, std)

    mk = lambda part, aug, shuffle: DataLoader(SignDataset(X[sp[part]], y[sp[part]], mean, std, aug),
                                               batch_size=a.batch, shuffle=shuffle, num_workers=0)
    dl_tr, dl_va, dl_te = mk("train", True, True), mk("val", False, False), mk("test", False, False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    hists, cnns, best = {}, {}, None
    for head in ("fc", "gap"):
        name = f"cnn_{head}"
        print(f"== Huấn luyện {name} ({n_params(SignNet(head=head)):,} tham số)")
        torch.manual_seed(SEED)
        model = SignNet(head=head)
        hist, train_s = train_model(model, dl_tr, dl_va, y[sp["val"]], a.epochs, 1e-3, a.patience)
        hist.to_csv(TAB_DIR / f"curves_{name}.csv", index=False)
        hists[name] = hist
        path = MODEL_DIR / f"{name}_best.pt"
        torch.save(model.state_dict(), path)
        if head == "fc":
            torch.save(model.state_dict(), MODEL_DIR / "cnn_best.pt")
        pv, _ = predict(model, dl_va)
        pt_, _ = predict(model, dl_te)
        mv, mt = metrics(y[sp["val"]], pv), metrics(y[sp["test"]], pt_)
        r = {"val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"], **mt,
             "fit_s": round(train_s, 1), "epochs_run": len(hist),
             "best_epoch": int(hist.loc[hist["val_loss"].idxmin(), "epoch"]),
             "model_kb": round(path.stat().st_size / 1024, 1)}
        append_result(RESULTS, {"experiment": name, "day": 5, "features": "pixels RGB 48×48 (chuẩn hóa train)",
                                "dim": 3 * 48 * 48, "classifier": f"SignNet head={head}, {n_params(model):,} tham số",
                                "scaler": True, **r})
        cnns[name] = (model, path, r, train_s, mean, std)
        if best is None or r["val_macro_f1"] > best[1]["val_macro_f1"]:
            best = (name, r, pt_)
        print(f"   test acc {mt['accuracy']:.4f}  macro F1 {mt['macro_f1']:.4f}")
    figure_curves(hists)
    save_confusion(y[sp["test"]], best[2], names, FIG_DIR / "fig_cm_cnn.png",
                   f"{best[0]} — test acc {best[1]['accuracy']:.3f}, macro F1 {best[1]['macro_f1']:.3f}")

    print("== MLP 1 tầng ẩn trên HOG")
    mlp = run_mlp(y, sp)
    print(f"   test acc {mlp['accuracy']:.4f}  macro F1 {mlp['macro_f1']:.4f}")

    tr = tradeoff_table(X, y, sp, cnns, mlp)
    tr.to_csv(TAB_DIR / "tradeoff.csv", index=False)
    print(tr.to_string(index=False))


if __name__ == "__main__":
    main()
