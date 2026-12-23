"""Test Ngày 3: số chiều HOG/LBP/HSV, bẫy LBP uniform, Harris 2 công thức, đếm góc, SIFT."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import b1_data as b1          # noqa: E402
import b4_features as b4      # noqa: E402

RNG = np.random.default_rng(0)
IM = RNG.integers(0, 256, (48, 48, 3), dtype=np.uint8)
HAS_DATA = (b1.SUBSET_DIR / "X.npy").exists()
need_data = pytest.mark.skipif(not HAS_DATA, reason="chưa chạy src/b1_data.py")


# ------------------------------------------------------------- số chiều tính tay
@pytest.mark.parametrize("h,w,dim", [(48, 48, 900), (128, 64, 3780), (32, 32, 324), (64, 64, 1764)])
def test_hog_dim_formula_matches_skimage(h, w, dim):
    assert b4.hog_dim(h, w) == dim
    assert b4.feat_hog(RNG.random((h, w))).size == dim


def test_dims_table_all_match():
    t = b4.feature_dims_table()
    assert t["khop"].all()
    assert dict(zip(t.feature, t.dim_code))["HOG+LBP+HSV"] == 1527


# ------------------------------------------------------------- LBP
def test_lbp_uniform_trap():
    assert b4.lbp_codes(IM, method="uniform").max() <= 9             # bất biến quay: 10 mã
    codes = b4.lbp_codes(IM, method="nri_uniform")
    assert codes.max() <= 58 and b4.lbp_n_bins() == 59
    assert b4.feat_lbp(IM).size == 531 and b4.feat_lbp(IM, method="uniform").size == 90


def test_lbp_cells_normalized():
    f = b4.feat_lbp(IM).reshape(9, 59)
    assert np.allclose(f.sum(1), 1, atol=1e-5)


def test_lbp_flat_image_border_effect():
    """Ảnh phẳng: bên trong chỉ một mã; viền 1 px ra mã khác vì skimage coi lân cận ngoài ảnh = 0."""
    flat = np.full((48, 48), 100, np.uint8)
    f = b4.feat_lbp(flat).reshape(9, 59)
    assert f[4].max() == pytest.approx(1)                             # ô giữa không chạm viền
    assert (np.delete(f, 4, 0).max(1) < 1).all()                      # 8 ô chạm viền bị lẫn mã viền
    assert len(np.unique(b4.lbp_codes(flat)[1:-1, 1:-1])) == 1


# ------------------------------------------------------------- HSV
def test_hsv_hist():
    f = b4.feat_hsv(IM).reshape(3, 32)
    assert np.allclose(f.sum(1), 1, atol=1e-5)
    red = np.zeros((10, 10, 3), np.uint8); red[..., 0] = 255
    h = b4.feat_hsv(red).reshape(3, 32)
    assert h[0, 0] == pytest.approx(1)                                # H=0 -> bin đầu
    blue = np.zeros((10, 10, 3), np.uint8); blue[..., 2] = 255
    assert b4.feat_hsv(blue).reshape(3, 32)[0, int(120 / 180 * 32)] == pytest.approx(1)   # H=120 trên thang 180


# ------------------------------------------------------------- Harris
def test_harris_matches_opencv_squared_trace():
    g = RNG.random((40, 37)).astype(np.float32) * 255
    ref = cv2.cornerHarris(g, 3, 3, 0.04)
    mine = b4.harris_response(g, 0.04, 3, 3, "harris")
    assert np.abs(mine - ref).max() / np.abs(ref).max() < 1e-5
    a, b, c = b4.structure_tensor(g)
    no_square = a * b - c * c - 0.04 * (a + b)                       # "lỗi chính tả" không bình phương
    assert not np.allclose(no_square, ref, rtol=1e-3)


def test_noble_formula():
    g = RNG.random((30, 30)).astype(np.float32)
    a, b, c = b4.structure_tensor(g)
    assert np.allclose(b4.harris_response(g, variant="noble"), (a * b - c * c) / (a + b + 1e-12))
    with pytest.raises(ValueError):
        b4.harris_response(g, variant="xyz")


def test_sobel_gx_highlights_vertical_edge():
    img = np.zeros((20, 20), np.float32); img[:, 10:] = 1                 # biên DỌC
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    assert np.abs(gx).max() > 0 and np.abs(gy).max() == 0


@pytest.mark.parametrize("kind,n", [("triangle", 3), ("inv_triangle", 3), ("square", 4), ("octagon", 0), ("circle", 0)])
def test_shape_corners_absolute_threshold(kind, n):
    assert b4.shape_corners(b4.synthetic_shape(kind))[0] == n


def test_relative_threshold_trap_on_circle():
    """0.01·R.max() trên hình tròn hoàn hảo vẫn 'tìm thấy' góc (R.max ≈ 0)."""
    circ = b4.synthetic_shape("circle")
    assert b4.count_corners_rel(circ) > 0
    assert cv2.cornerHarris(circ.astype(np.float32) / 255, 3, 3, 0.04).max() < 1e-6


def test_poly_vertices_synthetic():
    for kind, n in (("triangle", 3), ("square", 4), ("octagon", 8)):
        cs, _ = cv2.findContours(b4.synthetic_shape(kind), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        assert b4.poly_vertices(cs[0], eps=0.02) == n


# ------------------------------------------------------------- SIFT
def test_sift_matches_rotated_copy():
    base = cv2.GaussianBlur(RNG.integers(0, 256, (120, 120), dtype=np.uint8), (5, 5), 1.5)
    base = np.dstack([base] * 3)
    M = cv2.getRotationMatrix2D((60, 60), 20, 0.8)
    rot = cv2.warpAffine(base, M, (120, 120), borderMode=cv2.BORDER_REFLECT)
    r = b4.sift_match(base, rot)
    assert r["H"] is not None and r["inliers"].sum() >= 10


# ------------------------------------------------------------- đặc trưng cache + bảng
@need_data
def test_cached_features_shapes():
    n = len(np.load(b1.SUBSET_DIR / "y.npy"))
    for name, d in (("hog", 900), ("lbp", 531), ("hsv", 96), ("lbp_uniform10", 90), ("all", 1527)):
        assert b4.load_features(name).shape == (n, d), name


@need_data
def test_day3_tables():
    T = b1.TAB_DIR
    kn = pd.read_csv(T / "feature_knn.csv").set_index("feature")["accuracy"]
    assert kn["hog"] > kn["lbp"] > kn["lbp_uniform10"]                   # bẫy uniform làm tụt độ chính xác
    cor = pd.read_csv(T / "corners_by_shape.csv").set_index("shape")
    assert cor.loc["triangle", "harris_hull_abs"] > cor.loc["circle", "harris_hull_abs"] > cor.loc["octagon", "harris_hull_abs"]
    assert pd.read_csv(T / "sift_match.csv")["homography_found"].any()   # cảnh đối chứng khớp được
    for f in ("fig_hog.png", "fig_lbp.png", "fig_corners.png", "fig_sift.png"):
        assert (b1.FIG_DIR / f).exists(), f
