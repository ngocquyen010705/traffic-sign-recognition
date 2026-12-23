"""Test Ngày 4–5: chia theo track, pipeline không rò rỉ, bảng kết quả, CNN (tham số, augmentation, eval)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import b1_data as b1          # noqa: E402
import b6_cnn as b6           # noqa: E402

HAS_DATA = (b1.SUBSET_DIR / "X.npy").exists()
need_data = pytest.mark.skipif(not HAS_DATA, reason="chưa chạy src/b1_data.py")
T = b1.TAB_DIR


# ------------------------------------------------------------- chia dữ liệu
@need_data
def test_splits_by_track_no_leak_and_same_test_as_day1():
    sp = b1.load_splits()
    meta = pd.read_csv(b1.SUBSET_DIR / "meta.csv")
    tr, va, te = (set(meta.loc[sp[k], "track"]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(np.concatenate(list(sp.values()))) == len(meta)
    old = np.load(b1.SUBSET_DIR / "split.npz")
    assert np.array_equal(np.sort(sp["test"]), np.sort(old["test_idx"]))          # test không đổi
    assert set(sp["train"]) | set(sp["val"]) == set(old["train_idx"])
    y = np.load(b1.SUBSET_DIR / "y.npy")
    assert (np.bincount(y[sp["val"]], minlength=15) > 0).all()                    # lớp nào cũng có val
    info = json.loads((b1.SUBSET_DIR / "splits.json").read_text(encoding="utf-8"))
    assert "track" in info["method"]


def test_scaler_fit_only_on_train():
    from b5_classic import pipe
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(0, 1, (50, 4)), rng.normal(100, 1, (50, 4))
    m = pipe(LogisticRegression()).fit(Xtr, rng.integers(0, 2, 50))
    assert np.allclose(m.named_steps["standardscaler"].mean_, Xtr.mean(0))      # không thấy test
    m.predict(Xte)
    assert np.allclose(m.named_steps["standardscaler"].mean_, Xtr.mean(0))


# ------------------------------------------------------------- CNN
@pytest.mark.parametrize("head,total", [("fc", 1_323_823), ("gap", 141_999)])
def test_cnn_param_count_by_hand(head, total):
    t = b6.param_table(b6.SignNet(head=head), head)
    assert (t["tinh_tay"] == t["pytorch"]).all()
    assert t.iloc[-1]["pytorch"] == total


def test_doc_table_misses_batchnorm():
    m = b6.SignNet(head="fc")
    no_bn = sum(p.numel() for mod in m.modules() if not isinstance(mod, torch.nn.BatchNorm2d)
                for p in mod.parameters(recurse=False))
    assert no_bn == 1_323_183 and b6.n_params(m) - no_bn == 640
    fc1 = 4608 * 256 + 256
    assert 0.89 < fc1 / b6.n_params(m) < 0.90


def test_cnn_shapes():
    for head in ("fc", "gap"):
        m = b6.SignNet(head=head).eval()
        assert m.features(torch.zeros(2, 3, 48, 48)).shape == (2, 128, 6, 6)
        assert m(torch.zeros(2, 3, 48, 48)).shape == (2, 15)


def test_augmentation_has_no_flip_and_only_on_train():
    names = [type(t).__name__ for t in b6.train_augment().transforms]
    assert not any("Flip" in n for n in names)
    X = np.random.default_rng(0).integers(0, 256, (4, 48, 48, 3), dtype=np.uint8)
    ds_eval = b6.SignDataset(X, np.zeros(4), [0.5] * 3, [0.25] * 3, augment=False)
    assert torch.equal(ds_eval[0][0], ds_eval[0][0])                              # không ngẫu nhiên
    expect = (torch.from_numpy(X[0]).permute(2, 0, 1).float() / 255 - 0.5) / 0.25
    assert torch.allclose(ds_eval[0][0], expect)
    ds_tr = b6.SignDataset(X, np.zeros(4), [0.5] * 3, [0.25] * 3, augment=True)
    torch.manual_seed(1)
    a = ds_tr[0][0]
    torch.manual_seed(2)
    assert not torch.equal(a, ds_tr[0][0])


def test_mean_std_from_train_only():
    X = np.zeros((10, 48, 48, 3), np.uint8)
    X[:5] = 255
    m, s = b6.channel_mean_std(X[:5])
    assert np.allclose(m, 1) and np.allclose(s, 0)


def test_predict_uses_eval_mode():
    m = b6.SignNet(head="fc")
    m.train()
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(8, 3, 48, 48),
                                                                    torch.zeros(8, dtype=torch.long)), batch_size=4)
    p1, _ = b6.predict(m, dl)
    p2, _ = b6.predict(m, dl)
    assert not m.training and np.array_equal(p1, p2)                              # dropout tắt -> ổn định


# ------------------------------------------------------------- bảng kết quả
@need_data
def test_day4_results_table():
    r = pd.read_csv(T / "results.csv")
    fsets = {"color_hsv", "lbp", "hog", "hog_lbp_hsv"}
    d4 = r[(r["day"] == 4) & (r["scaler"] == True) & r["features"].isin(fsets)    # noqa: E712
           & ~r["experiment"].str.contains("tuned")]
    assert len(d4) == 20
    assert set(d4["classifier"]) == {"logreg", "gauss_nb", "knn3", "svm_rbf", "random_forest"}
    acc = d4.set_index("experiment")["accuracy"]
    assert acc["svm_rbf__hog"] > acc["gauss_nb__hog"]                             # NB kém hơn trên HOG
    assert acc["svm_rbf__hog"] > acc["svm_rbf__color_hsv"]                        # hình dạng > màu
    e = r.set_index("experiment")["accuracy"]
    # đặc trưng đã chuẩn hóa sẵn: thiếu scaler gần như không sao; khác thang đo: sập
    assert abs(e["svm_rbf__hog_lbp_hsv__NO_SCALER"] - acc["svm_rbf__hog_lbp_hsv"]) < 0.03
    assert e["svm_rbf__hog+hsvCOUNTS__NO_SCALER"] < 0.5 < 0.9 < e["svm_rbf__hog+hsvCOUNTS__SCALER"]
    gs = pd.read_csv(T / "gridsearch_svm.csv")
    assert len(gs) == 2 * 9
    km = pd.read_csv(T / "kmeans.csv")
    assert km["ARI_vs_class"].max() < 0.9
    assert len(pd.read_csv(T / "confused_pairs.csv")) == 10
    for f in ("fig_pca.png", "fig_kmeans.png", "fig_cm.png", "fig_errors.png"):
        assert (b1.FIG_DIR / f).exists(), f


@need_data
@pytest.mark.skipif(not (b1.TAB_DIR / "tradeoff.csv").exists(), reason="chưa chạy src/b6_cnn.py")
def test_day5_results():
    r = pd.read_csv(T / "results.csv").set_index("experiment")
    for e in ("cnn_fc", "cnn_gap", "mlp256__hog"):
        assert e in r.index and 0.5 < r.loc[e, "accuracy"] <= 1
    tr = pd.read_csv(T / "tradeoff.csv")
    assert {"cnn_fc", "cnn_gap", "mlp256__hog"} <= set(tr["model"])
    cp = pd.read_csv(T / "cnn_params.csv")
    assert cp["khop"].all()
    for f in ("fig_augment.png", "fig_curves.png", "fig_cm_cnn.png"):
        assert (b1.FIG_DIR / f).exists(), f
