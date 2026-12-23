"""Test Ngày 1: quy ước màu, mask HSV, gamma, histogram, dữ liệu, baseline.

Chạy:  .venv\\Scripts\\python -m pytest -q tests
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import b1_data as b1          # noqa: E402
import b2_color as b2         # noqa: E402
import b3_preprocess as b3    # noqa: E402

HAS_DATA = (b1.SUBSET_DIR / "X.npy").exists()
need_data = pytest.mark.skipif(not HAS_DATA, reason="chưa chạy src/b1_data.py")


def solid(rgb, size=8):
    return np.full((size, size, 3), rgb, np.uint8)


# ------------------------------------------------------------- Bẫy 1: BGR vs RGB
def test_read_rgb_returns_rgb(tmp_path):
    p = tmp_path / "ảnh_đỏ.png"                       # tên Unicode, như trên Windows
    bgr_red = solid((0, 0, 255))                       # OpenCV: đỏ = (B,G,R) = (0,0,255)
    ok, buf = cv2.imencode(".png", bgr_red)
    buf.tofile(str(p))
    rgb = b1.read_rgb(p)
    assert tuple(rgb[0, 0]) == (255, 0, 0)             # sau read_rgb: R=255


def test_write_read_roundtrip(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    b1.write_rgb(tmp_path / "x.png", img)
    assert np.array_equal(b1.read_rgb(tmp_path / "x.png"), img)


# ------------------------------------------------------------- Bẫy 2: H ∈ [0,179]
def test_opencv_hue_is_half_degree():
    h = b2.rgb_to_hsv(solid((0, 0, 255)))[0, 0, 0]     # xanh lam thuần = 240°
    assert h == 120
    h = b2.rgb_to_hsv(solid((0, 255, 0)))[0, 0, 0]     # lục thuần = 120°
    assert h == 60


def test_red_mask_needs_two_ranges():
    red_lo = solid((220, 30, 10))      # Hue ≈ 3   (đầu vòng)
    red_hi = solid((220, 10, 40))      # Hue ≈ 176 (cuối vòng)
    assert b2.rgb_to_hsv(red_lo)[0, 0, 0] <= 10
    assert b2.rgb_to_hsv(red_hi)[0, 0, 0] >= 170
    assert b2.mask_ratio(b2.red_mask(red_lo)) == 1.0
    assert b2.mask_ratio(b2.red_mask(red_hi)) == 1.0
    assert b2.mask_ratio(b2.red_mask_single_range(red_hi)) == 0.0   # lỗi kinh điển


def test_blue_mask_and_exclusions():
    assert b2.mask_ratio(b2.blue_mask(solid((20, 60, 200)))) == 1.0
    for c in [(255, 255, 255), (0, 0, 0), (128, 128, 128), (220, 30, 10)]:
        assert b2.mask_ratio(b2.blue_mask(solid(c))) == 0.0
    for c in [(255, 255, 255), (0, 0, 0), (20, 60, 200), (240, 220, 40)]:
        assert b2.mask_ratio(b2.red_mask(solid(c))) == 0.0


def test_bgr2hsv_on_rgb_is_wrong():
    """Dùng nhầm COLOR_BGR2HSV trên ảnh RGB: đỏ thành xanh lam."""
    red = solid((220, 30, 10))
    wrong = cv2.cvtColor(red, cv2.COLOR_BGR2HSV)
    assert 100 <= wrong[0, 0, 0] <= 130


def test_color_roundtrips():
    img = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert np.abs(b2.hsv_to_rgb(b2.rgb_to_hsv(img)).astype(int) - img).max() <= 8
    # Lab uint8 bị lượng tử 8 bit -> sai lệch nhỏ trung bình nhưng đỉnh có thể >10 ở màu bão hòa
    err8 = np.abs(b2.lab_to_rgb(b2.rgb_to_lab(img)).astype(int) - img)
    assert err8.mean() < 1.5 and err8.max() <= 20
    # Lab float32 (đầu vào RGB float [0,1]) quay ngược sai lệch < ~1/255 (OpenCV xấp xỉ nội bộ)
    f = img.astype(np.float32) / 255
    back = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2LAB), cv2.COLOR_LAB2RGB)
    assert np.abs(back - f).max() < 0.01 < err8.max() / 255
    g = b2.rgb_to_gray(solid((100, 100, 100)))
    assert g[0, 0] == 100


def test_geometry_identity_and_flip():
    img = np.random.default_rng(2).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    assert np.array_equal(b2.affine(img), img)
    assert np.array_equal(b2.flip_h(b2.flip_h(img)), img)
    assert np.array_equal(b2.flip_h(img)[:, 0], img[:, -1])


# ------------------------------------------------------------- Bẫy 3: gamma & float
def test_gamma_convention():
    f = np.full((4, 4), 64, np.uint8)                  # 64/255 ≈ 0.251
    darker = b3.gamma_correct(f, 2.0)[0, 0]            # 0.251^2 = 0.063 -> 16
    brighter = b3.gamma_correct(f, 0.5)[0, 0]          # 0.251^0.5 = 0.501 -> 128
    assert darker == 16 and brighter == 128
    assert np.array_equal(b3.gamma_correct(f, 1.0), f)
    full = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = b3.gamma_correct(full, 2.2)
    assert out[0, 0] == 0 and out[-1, -1] == 255       # 0 và 1 là điểm bất động


def test_float_before_divide():
    img = np.array([[128]], np.uint8)
    assert b3.to_float01(img).dtype == np.float32
    assert abs(b3.to_float01(img)[0, 0] - 128 / 255) < 1e-6
    assert (img // 255)[0, 0] == 0                     # chia nguyên: ra 0 hết


def test_auto_gamma_hits_target():
    dark = (np.random.default_rng(3).random((48, 48, 3)) * 60 + 10).astype(np.uint8)
    out = b3.auto_gamma(dark, 0.5)
    v = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)[..., 2].mean() / 255
    assert abs(v - 0.5) < 0.08


# ------------------------------------------------------------- Bẫy 4: equalize ảnh màu
def _hue_err(a, b):
    ha = b2.rgb_to_hsv(a)[..., 0].astype(int)
    hb = b2.rgb_to_hsv(b)[..., 0].astype(int)
    d = np.abs(ha - hb)
    return np.minimum(d, 180 - d)


def test_equalize_on_luma_keeps_color_per_channel_does_not():
    rng = np.random.default_rng(4)
    # ảnh tối, ám vàng cam: R cao, G vừa, B rất thấp
    base = rng.random((48, 48, 1)) * 0.4 + 0.1
    img = to8(np.concatenate([base * 1.0, base * 0.6, base * 0.15], axis=2))
    good = b3.equalize_color(img, "hsv")
    bad = b3.equalize_per_channel_WRONG(img)
    assert _hue_err(img, good).mean() < 3
    assert _hue_err(img, bad).mean() > 10              # kênh B bị kéo giãn -> lệch màu
    gray = np.repeat(to8(base), 3, axis=2)
    eq = b3.equalize_color(gray, "lab")
    assert np.abs(eq.astype(int) - eq[..., :1].astype(int)).max() <= 2   # ảnh xám vẫn xám


def to8(f):
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def test_clahe_and_normalize_shapes_and_effect():
    img = (np.random.default_rng(5).random((48, 48, 3)) * 50 + 20).astype(np.uint8)
    for fn in (b3.clahe_color, b3.normalize_brightness, b3.equalize_color):
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert b3.luma(out).std() > b3.luma(img).std()        # tăng tương phản
    m = b3.luma(b3.normalize_brightness(img)).mean()
    assert abs(m - 128) < 10


# ------------------------------------------------------------- dữ liệu thật
@need_data
def test_subset_arrays_and_load_time():
    t0 = time.time()
    X, y, split, meta = b1.load_subset()
    assert time.time() - t0 < 1.0, "nạp dữ liệu phải < 1 giây"
    assert X.dtype == np.uint8 and X.shape[1:] == (48, 48, 3)
    assert len(X) == len(y) == len(meta)
    assert set(np.unique(y)) == set(range(15))
    assert np.bincount(y).max() <= 500
    assert 6000 <= len(X) <= 7500


@need_data
def test_split_has_no_track_leak():
    X, y, split, meta = b1.load_subset()
    tr, te = split["train"], split["test"]
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(y)
    assert not set(meta.loc[tr, "track"]) & set(meta.loc[te, "track"])
    frac = np.bincount(y[te], minlength=15) / np.bincount(y, minlength=15)
    assert frac.min() > 0.1 and frac.max() < 0.35


@need_data
def test_subset_is_rgb_red_signs_redder_than_blue():
    X, y, split, meta = b1.load_subset()
    red = X[meta["group"] == "red_circle"].reshape(-1, 3).mean(0)
    blue = X[meta["group"] == "blue_circle"].reshape(-1, 3).mean(0)
    assert red[0] > red[2]            # kênh 0 là R
    assert blue[2] > blue[0]          # kênh 2 là B


@need_data
def test_mask_ratio_by_group():
    tab = pd.read_csv(b1.TAB_DIR / "mask_ratio.csv")
    g = tab.groupby("group")[["red", "blue"]].mean()
    assert g.loc["blue_circle", "blue"] > 3 * g.loc["blue_circle", "red"]
    assert g.loc["red_circle", "red"] > 3 * g.loc["red_circle", "blue"]
    assert g.loc["blue_circle", "blue"] > g.drop("blue_circle")["blue"].max()


@need_data
def test_result_tables_exist():
    bt = pd.read_csv(b1.TAB_DIR / "brightness_std.csv")
    goc = bt.loc[bt.method == "goc", "std_between"].item()
    for m in ("equalize_L", "clahe_L", "normalize_L", "auto_gamma"):
        assert bt.loc[bt.method == m, "std_between"].item() < goc
    bl = pd.read_csv(b1.TAB_DIR / "baseline.csv")
    row = bl[bl.experiment == "baseline_gray2304_knn3"].iloc[0]
    assert row["dim"] == 2304 and 0.2 < row["accuracy"] <= 1.0
    for f in ("fig_class_dist.png", "fig_color_masks.png", "fig_color_spaces.png",
              "fig_preprocess.png", "fig_cm_baseline.png"):
        assert (b1.FIG_DIR / f).exists(), f
