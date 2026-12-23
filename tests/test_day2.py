"""Test Ngày 2: tích chập/tương quan, nhiễu & khử nhiễu, DFT, Otsu, hình thái học, preprocess.

Chạy:  .\\.venv\\Scripts\\python -m pytest -q tests
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import b1_data as b1          # noqa: E402
import b3_preprocess as b3    # noqa: E402

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (20, 23)).astype(np.float32)        # không vuông để bắt lỗi chỉ số
HAS_DATA = (b1.SUBSET_DIR / "X.npy").exists()
need_data = pytest.mark.skipif(not HAS_DATA, reason="chưa chạy src/b1_data.py")


# ------------------------------------------------------------- tích chập vs tương quan
@pytest.mark.parametrize("name", list(b3.KERNELS))
def test_corr_matches_filter2D(name):
    k = b3.KERNELS[name]
    assert np.allclose(b3.my_conv2d(IMG, k, "corr"), cv2.filter2D(IMG, -1, k), atol=1e-3)


@pytest.mark.parametrize("name", list(b3.KERNELS))
def test_conv_matches_true_convolution(name):
    k = b3.KERNELS[name]
    assert np.allclose(b3.my_conv2d(IMG, k, "conv"), ndimage.convolve(IMG, k, mode="mirror"), atol=1e-3)


def test_filter2D_is_correlation_not_convolution():
    k = b3.KERNELS["sobel_x"]
    f2d = cv2.filter2D(IMG, -1, k)
    conv = b3.my_conv2d(IMG, k, "conv")
    assert not np.allclose(f2d, conv)            # filter2D KHÔNG phải tích chập
    assert np.allclose(conv, -f2d, atol=1e-3)    # Sobel phản đối xứng: tích chập = − tương quan


def test_symmetric_kernel_conv_equals_corr():
    for name in ("mean3", "gauss3", "laplace4", "sharpen"):
        k = b3.KERNELS[name]
        assert np.allclose(b3.my_conv2d(IMG, k, "conv"), b3.my_conv2d(IMG, k, "corr"))


def test_sobel_sign_on_ramp():
    """Ảnh sáng dần sang phải: tương quan với Sobel_x [-1 0 1] cho dương, tích chập cho âm."""
    ramp = np.tile(np.arange(10, dtype=np.float32) * 10, (7, 1))
    k = b3.KERNELS["sobel_x"]
    assert b3.my_conv2d(ramp, k, "corr")[3, 5] == pytest.approx(80)
    assert b3.my_conv2d(ramp, k, "conv")[3, 5] == pytest.approx(-80)


def test_color_and_bad_kernel():
    rgb = RNG.integers(0, 256, (9, 11, 3)).astype(np.float32)
    k = b3.KERNELS["random5x5"]
    assert np.allclose(b3.my_conv2d(rgb, k, "corr"), cv2.filter2D(rgb, -1, k), atol=1e-3)
    with pytest.raises(ValueError):
        b3.my_conv2d(IMG, np.ones((2, 2)), "conv")
    with pytest.raises(ValueError):
        b3.my_conv2d(IMG, np.ones((3, 3)), "xyz")


def test_border_is_reflect101():
    """Pixel góc với mean3: biên phản xạ không lặp mép (dcb|abcd)."""
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = b3.my_conv2d(a, np.ones((3, 3)) / 9, "corr")
    pad = np.pad(a, 1, mode="reflect")
    assert out[0, 0] == pytest.approx(pad[:3, :3].mean())
    assert np.allclose(out, cv2.filter2D(a, -1, np.ones((3, 3), np.float32) / 9, borderType=cv2.BORDER_REFLECT_101))


# ------------------------------------------------------------- nhiễu & khử nhiễu
def test_noise_generators():
    rng = np.random.default_rng(1)
    img = np.full((100, 100, 3), 128, np.uint8)
    g = b3.add_gaussian_noise(img, 20, rng)
    assert g.dtype == np.uint8 and abs(g.astype(float).std() - 20) < 1.0
    sp = b3.add_salt_pepper(img, 0.10, rng)
    bad = np.any(sp != 128, axis=2)
    assert abs(bad.mean() - 0.10) < 0.02
    assert set(np.unique(sp[bad])) <= {0, 255}
    assert np.all(sp[bad].min(1) == sp[bad].max(1))            # 3 kênh cùng bị hỏng


def test_median_beats_gaussian_on_salt_pepper():
    rng = np.random.default_rng(2)
    clean = cv2.GaussianBlur(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8), (7, 7), 2)
    noisy = b3.add_salt_pepper(clean, 0.05, rng)
    err = lambda a: np.abs(a.astype(int) - clean).mean()
    assert err(b3.DENOISERS["median3"](noisy)) < 0.5 * err(b3.DENOISERS["gauss5_s1"](noisy))


# ------------------------------------------------------------- DFT
def test_dft_lowpass_identity_and_dc():
    g = RNG.random((32, 32))
    assert np.allclose(b3.freq_filter(g, "ideal_lp", 1e9), g)
    assert b3.freq_filter(g, "gauss_lp", 5).mean() == pytest.approx(g.mean())   # LP giữ DC
    assert abs(b3.freq_filter(g, "gauss_hp", 5).mean()) < 1e-9                  # HP bỏ DC
    lp, hp = b3.freq_filter(g, "ideal_lp", 6), b3.freq_filter(g, "ideal_hp", 6)
    assert np.allclose(lp + hp, g)                                              # LP + HP = ảnh


def test_mask_centered_after_shift():
    m = b3.freq_mask((48, 48), "ideal_lp", 3)
    assert m[24, 24] == 1 and m[0, 0] == 0
    F = b3.dft_shifted(np.ones((48, 48)))
    assert np.unravel_index(np.abs(F).argmax(), F.shape) == (24, 24)            # DC ở tâm


def test_bug_forgot_ifftshift_is_checkerboard():
    g = RNG.random((32, 32))
    good = b3.freq_filter(g, "gauss_lp", 6)
    bad = b3.freq_filter_BUG_no_ifftshift(g, "gauss_lp", 6)
    y, x = np.indices(g.shape)
    assert np.allclose(bad, good * (-1.0) ** (x + y))       # bàn cờ đổi dấu, không đảo góc
    assert np.allclose(np.abs(bad), np.abs(good))


def test_bug_forgot_fftshift_loses_dc():
    g = RNG.random((32, 32)) + 5
    bad = b3.freq_filter_BUG_no_fftshift(g, "gauss_lp", 4)
    assert abs(bad.mean()) < 0.01 * g.mean()                # mất DC -> thực chất là lọc thông cao


def test_gibbs_ringing():
    rt = b3.ringing_table()
    ideal = rt[rt["filter"] == "ideal_lp"]["overshoot_%"]
    gauss = rt[rt["filter"] == "gauss_lp"]["overshoot_%"]
    assert ideal.min() > 5 and ideal.max() < 10             # Gibbs ≈ 9%
    assert gauss.max() < 1


# ------------------------------------------------------------- Otsu & hình thái học
def test_otsu_matches_opencv():
    rng = np.random.default_rng(3)
    for _ in range(20):
        a = np.concatenate([rng.normal(rng.integers(30, 100), 15, 500),
                            rng.normal(rng.integers(150, 220), 15, 500)])
        g = np.clip(a, 0, 255).astype(np.uint8).reshape(25, 40)
        t_cv, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert b3.otsu_threshold(g) == int(t_cv)


def test_opening_removes_specks_keeps_object_erosion_shrinks():
    m = np.zeros((60, 60), np.uint8)
    m[20:40, 20:40] = 255
    for y, x in [(2, 2), (5, 50), (50, 5), (55, 55), (10, 30)]:
        m[y, x] = 255
    assert b3.component_stats(m) == (6, 400)
    n_o, a_o = b3.component_stats(b3.clean_mask(m, "open"))
    n_e, a_e = b3.component_stats(b3.clean_mask(m, "erode"))
    assert n_o == 1 and a_o >= 0.98 * 400          # opening: hết rác, vật thể gần nguyên
    assert n_e == 1 and a_e <= 0.85 * 400          # erosion: hết rác nhưng teo vật thể


# ------------------------------------------------------------- preprocess(img, cfg)
def test_preprocess_flags():
    img = RNG.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    assert np.array_equal(b3.preprocess(img), img)
    assert np.array_equal(b3.preprocess(img, {"denoise": "median3"}), cv2.medianBlur(img, 3))
    assert np.array_equal(b3.preprocess(img, {"contrast": "clahe"}), b3.clahe_color(img))
    both = b3.preprocess(img, {"denoise": "median3", "contrast": "equalize"})
    assert np.array_equal(both, b3.equalize_color(cv2.medianBlur(img, 3)))   # khử nhiễu TRƯỚC
    with pytest.raises(KeyError):
        b3.preprocess(img, {"denoize": "median3"})


# ------------------------------------------------------------- bảng kết quả
@need_data
def test_day2_tables():
    T = b1.TAB_DIR
    best = pd.read_csv(T / "denoise_best.csv")
    sp = best[best["noise"] == "salt_pepper"]
    assert sp["best_psnr"].str.startswith("median").all()
    den = pd.read_csv(T / "denoise.csv")
    assert len(den) == 6 * len(b3.DENOISERS)
    cc = pd.read_csv(T / "conv_check.csv")
    assert cc["maxdiff_corr_vs_filter2D"].max() < 1e-3
    mt = pd.read_csv(T / "morph.csv").set_index(["group", "op"])
    assert mt.loc[("ALL", "open"), "main_area_kept_%"] > mt.loc[("ALL", "erode"), "main_area_kept_%"]
    assert mt.loc[("ALL", "open"), "junk"] < mt.loc[("ALL", "raw"), "junk"]
    ab = pd.read_csv(T / "ablation.csv").set_index("experiment")
    base = pd.read_csv(T / "baseline.csv").set_index("experiment")
    assert ab.loc["baseline_gray2304_knn3", "accuracy"] == base.loc["baseline_gray2304_knn3", "accuracy"]
    assert len(ab) >= 2
    for f in ("fig_denoise.png", "fig_dft.png", "fig_ringing.png", "fig_morph.png"):
        assert (b1.FIG_DIR / f).exists(), f
