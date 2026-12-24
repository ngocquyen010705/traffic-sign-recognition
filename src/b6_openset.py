"""Ngày 6 — CNN tập mở (open-set): thêm lớp thứ 16 "khác" để TỪ CHỐI biển ngoài 15 lớp.

Vấn đề: CNN 15 lớp (Ngày 5) gặp 'cấm rẽ phải', 'tốc độ 40'… vẫn phải chọn 1 trong 15 lớp,
softmax ≈ 1.00 -> báo động nhầm. Ngưỡng softmax không cứu được vì mô hình tự tin sai.
Cách làm: lớp 'khác' = 28 lớp GTSRB CÒN LẠI (tốc độ 60/100/120, các biển cấm/cảnh báo khác…),
chia theo track y như 15 lớp chính. KHÔNG dùng ảnh đường phố nào để huấn luyện.

Chạy:
    python src/b6_openset.py         # dựng tập 'khác', train SignNet 16 lớp, ghi results.csv + openset.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import (CLASS_IDS, RAW_DIR, SEED, SUBSET_DIR, TAB_DIR,  # noqa: E402
                     load_splits, load_subset, read_rgb, resize_to, track_split)
from b6_cnn import (MODEL_DIR, RESULTS, SignDataset, SignNet, channel_mean_std,  # noqa: E402
                    n_params, predict, train_model)
from evaluate import append_result, metrics  # noqa: E402

OTHER = 15                                     # nhãn của lớp 'khác'
OTHER_IDS = [c for c in range(43) if c not in CLASS_IDS]
PER_CLASS = 120


def build_other(per_class: int = PER_CLASS, seed: int = SEED):
    """Ảnh 28 lớp GTSRB ngoài tập con, cắt ROI, 48×48; chia train/val/test theo track (70/15/15)."""
    p = SUBSET_DIR / "other.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return d["X"], d["cid"], {k: d[k] for k in ("train", "val", "test")}
    rng = np.random.default_rng(seed)
    X, rows = [], []
    for cid in OTHER_IDS:
        gt = pd.read_csv(RAW_DIR / f"{cid:05d}" / f"GT-{cid:05d}.csv", sep=";")
        for _, r in gt.iloc[np.sort(rng.choice(len(gt), min(per_class, len(gt)), replace=False))].iterrows():
            img = read_rgb(RAW_DIR / f"{cid:05d}" / r["Filename"])
            X.append(resize_to(img[r["Roi.Y1"]:r["Roi.Y2"] + 1, r["Roi.X1"]:r["Roi.X2"] + 1]))
            rows.append({"label": cid, "track": cid * 1000 + int(r["Filename"].split("_")[0])})
    meta = pd.DataFrame(rows)
    rest, test = track_split(meta, 0.15, seed)
    sub = meta.loc[rest].reset_index(drop=True)
    tr, va = track_split(sub, 0.15 / 0.85, seed + 1)
    sp = {"train": rest[tr], "val": rest[va], "test": test}
    X = np.stack(X).astype(np.uint8)
    np.savez(p, X=X, cid=meta["label"].to_numpy(), **sp)
    return X, meta["label"].to_numpy(), sp


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    torch.manual_seed(SEED)
    X, y, _, _ = load_subset()
    sp = load_splits()
    Xo, cid_o, spo = build_other()
    print(f"lớp 'khác': {len(Xo)} ảnh từ {len(OTHER_IDS)} lớp GTSRB; "
          f"train {len(spo['train'])} / val {len(spo['val'])} / test {len(spo['test'])}")

    def part(k):
        return (np.concatenate([X[sp[k]], Xo[spo[k]]]),
                np.concatenate([y[sp[k]], np.full(len(spo[k]), OTHER)]))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = part("train"), part("val"), part("test")
    mean, std = channel_mean_std(Xtr)
    mk = lambda Xa, ya, aug, sh: DataLoader(SignDataset(Xa, ya, mean, std, aug), batch_size=64, shuffle=sh)

    model = SignNet(n_cls=16, head="fc")
    hist, train_s = train_model(model, mk(Xtr, ytr, True, True), mk(Xva, yva, False, False), yva, a.epochs, 1e-3, 5)
    hist.to_csv(TAB_DIR / "curves_cnn_fc_open16.csv", index=False)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, MODEL_DIR / "cnn_fc_open16_best.pt")

    # (1) đúng test 15 lớp của Ngày 4–5: độ chính xác tập đóng còn giữ không?
    p15, _ = predict(model, mk(X[sp["test"]], y[sp["test"]], False, False))
    m15 = metrics(y[sp["test"]], p15)
    # (2) test lớp 'khác' (biển GTSRB ngoài 15 lớp, track chưa từng thấy): bị từ chối bao nhiêu?
    po, _ = predict(model, mk(Xo[spo["test"]], np.full(len(spo["test"]), OTHER), False, False))
    reject = float((po == OTHER).mean())
    # (3) mô hình 15 lớp gốc trên cùng ảnh 'khác': không thể từ chối -> luôn sai
    rows = [{"model": "cnn_fc (15 lớp, Ngày 5)", "test15_acc": pd.read_csv(RESULTS).set_index("experiment").loc["cnn_fc", "accuracy"],
             "other_test_rejected": 0.0, "n_params": 1_323_823},
            {"model": "cnn_fc_open16 (15 lớp + 'khác')", "test15_acc": m15["accuracy"],
             "test15_wrongly_rejected": float((p15 == OTHER).mean()), "other_test_rejected": reject,
             "n_params": n_params(model)}]
    per = pd.DataFrame({"class_id": cid_o[spo["test"]], "rejected": po == OTHER}).groupby("class_id")["rejected"].mean()
    pd.DataFrame(rows).round(4).to_csv(TAB_DIR / "openset.csv", index=False)
    per.round(3).to_csv(TAB_DIR / "openset_per_class.csv")
    append_result(RESULTS, {"experiment": "cnn_fc_open16", "day": 6, "features": "pixels RGB 48×48 (chuẩn hóa train)",
                            "dim": 3 * 48 * 48, "classifier": f"SignNet fc 16 lớp (15 + 'khác'), {n_params(model):,} tham số",
                            "scaler": True, **m15, "fit_s": round(train_s, 1), "epochs_run": len(hist),
                            "other_test_rejected": round(reject, 4)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("Tỉ lệ từ chối theo lớp GTSRB 'khác':\n", per.round(2).to_string())


if __name__ == "__main__":
    main()
