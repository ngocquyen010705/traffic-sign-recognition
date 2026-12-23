"""Bài 4 (4A→4F) — Trích đặc trưng: HOG, LBP, histogram màu HSV, Canny, Harris, SIFT.

SỐ CHIỀU — suy ra bằng tay (xem `feature_dims_table`, đối chiếu với code):
    HOG 48×48, ô 8×8, block 2×2 ô, bước 1 ô, 9 hướng:
        48/8 = 6 ô mỗi chiều -> 6−2+1 = 5 block mỗi chiều -> 5·5 block × (2·2 ô × 9) = 900
    HOG 64×128 (người đi bộ):  8×16 ô -> 7×15 block × 36 = 3780
    LBP P=8 'nri_uniform': P(P−1)+2 mẫu uniform + 1 bin gộp = 58 + 1 = 59; chia 3×3 ô -> 531
    HSV: 3 kênh × 32 bin = 96             Ghép cả ba: 900 + 531 + 96 = 1527

BẪY skimage: method='uniform' là bản BẤT BIẾN QUAY -> chỉ P+2 = 10 mã (0..9).
Muốn 59 bin như slide phải dùng method='nri_uniform' (mã 0..58).

Chạy:
    python src/b4_features.py      # bảng số chiều, đặc trưng cache, góc theo hình dạng, SIFT, hình
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import (CLASSES, FIG_DIR, RAW_DIR, ROOT, TAB_DIR,  # noqa: E402
                     load_subset, read_rgb)

FEAT_DIR = ROOT / "data" / "features"

HOG_ORI, HOG_PPC, HOG_CPB = 9, 8, 2
LBP_P, LBP_R, LBP_GRID = 8, 1, 3
HSV_BINS = 32


# ================================================================ số chiều tính tay
def hog_dim(h: int, w: int, ppc: int = HOG_PPC, cpb: int = HOG_CPB, ori: int = HOG_ORI) -> int:
    """(số ô − cpb + 1) block mỗi chiều × (cpb² ô × ori bin) mỗi block."""
    by, bx = h // ppc - cpb + 1, w // ppc - cpb + 1
    return by * bx * cpb * cpb * ori


def lbp_n_bins(P: int = LBP_P, method: str = "nri_uniform") -> int:
    """default: 2^P (256);  nri_uniform: P(P−1)+3 (59);  uniform (bất biến quay): P+2 (10)."""
    return {"default": 2 ** P, "nri_uniform": P * (P - 1) + 3, "uniform": P + 2}[method]


def lbp_dim(grid: int = LBP_GRID, P: int = LBP_P, method: str = "nri_uniform") -> int:
    return grid * grid * lbp_n_bins(P, method)


def hsv_dim(bins: int = HSV_BINS) -> int:
    return 3 * bins


# ================================================================ đặc trưng
def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb


def feat_hog(img: np.ndarray, visualize: bool = False):
    """HOG skimage: 9 hướng không dấu (0–180°), ô 8×8, block 2×2, chuẩn hóa block L2-Hys."""
    return hog(to_gray(img), orientations=HOG_ORI, pixels_per_cell=(HOG_PPC, HOG_PPC),
               cells_per_block=(HOG_CPB, HOG_CPB), block_norm="L2-Hys", visualize=visualize)


def lbp_codes(img: np.ndarray, P: int = LBP_P, R: float = LBP_R, method: str = "nri_uniform"):
    return local_binary_pattern(to_gray(img), P, R, method=method)


def feat_lbp(img: np.ndarray, grid: int = LBP_GRID, P: int = LBP_P, R: float = LBP_R,
             method: str = "nri_uniform") -> np.ndarray:
    """LBP chia grid×grid ô, histogram mỗi ô CHUẨN HÓA tổng = 1 rồi ghép (ô to không át ô nhỏ)."""
    lbp = lbp_codes(img, P, R, method)
    nb = lbp_n_bins(P, method)
    h, w = lbp.shape
    out = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid]
            hist, _ = np.histogram(cell, bins=nb, range=(0, nb))
            out.append(hist / (hist.sum() + 1e-7))
    return np.concatenate(out)


def feat_hsv(rgb: np.ndarray, bins: int = HSV_BINS) -> np.ndarray:
    """Histogram H, S, V mỗi kênh `bins` bin, mỗi kênh chuẩn hóa tổng = 1.
    H của OpenCV ∈ [0,180) nên range H là (0,180), không phải (0,256)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = []
    for c, hi in zip(range(3), (180, 256, 256)):
        hist = cv2.calcHist([hsv], [c], None, [bins], [0, hi]).ravel()
        out.append(hist / (hist.sum() + 1e-7))
    return np.concatenate(out)


FEATURES = {
    "hog": feat_hog,
    "lbp": feat_lbp,
    "hsv": feat_hsv,
    "lbp_uniform10": lambda im: feat_lbp(im, method="uniform"),   # chỉ để chứng minh bẫy
}


def extract(X: np.ndarray, name: str) -> np.ndarray:
    return np.stack([FEATURES[name](x) for x in X]).astype(np.float32)


def load_features(name: str, X: np.ndarray | None = None, recompute: bool = False) -> np.ndarray:
    """Đặc trưng cache ở data/features/<name>.npy (dùng lại ở Ngày 4–5).
    'all' = ghép hog + lbp + hsv (1527 chiều)."""
    if name == "all":
        return np.hstack([load_features(n, X, recompute) for n in ("hog", "lbp", "hsv")])
    p = FEAT_DIR / f"{name}.npy"
    if p.exists() and not recompute:
        return np.load(p)
    if X is None:
        X = load_subset()[0]
    F = extract(X, name)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(p, F)
    return F


def feature_dims_table() -> pd.DataFrame:
    """Số chiều tính tay vs số chiều code thực sự trả về."""
    rng = np.random.default_rng(0)
    im48 = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    rows = [
        ("HOG 48×48", "48/8=6 ô -> 6−2+1=5 block -> 5·5·2·2·9", hog_dim(48, 48), feat_hog(im48).size),
        ("HOG 64×128", "8×16 ô -> 7×15 block × 36", hog_dim(128, 64), feat_hog(np.zeros((128, 64))).size),
        ("HOG 32×32 (bẫy)", "4×4 ô -> 3×3 block × 36", hog_dim(32, 32), feat_hog(im48[:32, :32]).size),
        ("LBP nri_uniform 1 ô", "P(P−1)+2 + 1 = 58 + 1", lbp_n_bins(), feat_lbp(im48, grid=1).size),
        ("LBP nri_uniform 3×3", "9 × 59", lbp_dim(), feat_lbp(im48).size),
        ("LBP uniform 3×3 (bẫy)", "9 × (P+2) = 9 × 10", lbp_dim(method="uniform"),
         feat_lbp(im48, method="uniform").size),
        ("LBP default 1 ô", "2^8", lbp_n_bins(method="default"), feat_lbp(im48, grid=1, method="default").size),
        ("HSV 32 bin", "3 × 32", hsv_dim(), feat_hsv(im48).size),
        ("HOG+LBP+HSV", "900 + 531 + 96", hog_dim(48, 48) + lbp_dim() + hsv_dim(),
         feat_hog(im48).size + feat_lbp(im48).size + feat_hsv(im48).size),
    ]
    df = pd.DataFrame(rows, columns=["feature", "cach_tinh", "dim_tinh_tay", "dim_code"])
    df["khop"] = df["dim_tinh_tay"] == df["dim_code"]
    return df


# ================================================================ Harris (2 công thức)
def structure_tensor(gray: np.ndarray, block: int = 3, ksize: int = 3):
    """S = Σ_cửa sổ [[Ix², IxIy], [IxIy, Iy²]] — Sobel ksize, cửa sổ hộp block×block.
    Hệ số 1/(2^(ksize−1)·block) giống hệt cv2.cornerHarris với ảnh float."""
    g = gray.astype(np.float32)
    s = 1.0 / ((1 << (ksize - 1)) * block)
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize) * s     # Gx: đạo hàm theo x -> làm nổi BIÊN DỌC
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize) * s
    box = lambda a: cv2.boxFilter(a, -1, (block, block), normalize=False)
    return box(ix * ix), box(iy * iy), box(ix * iy)


def harris_response(gray, k: float = 0.04, block: int = 3, ksize: int = 3,
                    variant: str = "harris", eps: float = 1e-12) -> np.ndarray:
    """variant='harris' (Harris & Stephens 1988):  R = det(S) − κ·[trace(S)]²   (κ ∈ [0.04, 0.15])
       variant='noble'  (Noble 1989):              R = det(S) / (trace(S) + ε)   (không cần κ)
    cv2.cornerHarris dùng bản 'harris' CÓ bình phương."""
    a, b, c = structure_tensor(gray, block, ksize)
    det, tr = a * b - c * c, a + b
    if variant == "harris":
        return det - k * tr * tr
    if variant == "noble":
        return det / (tr + eps)
    raise ValueError(variant)


def count_corners(R: np.ndarray, thr: float, nms: int = 3) -> tuple[int, np.ndarray]:
    """Đếm góc = cực đại cục bộ (non-max suppression trong cửa sổ nms×nms) vượt ngưỡng thr.
    cv2.cornerHarris chỉ trả BẢN ĐỒ response, không phải danh sách góc."""
    peak = (R == cv2.dilate(R, np.ones((nms, nms), np.uint8))) & (R > thr)
    ys, xs = np.nonzero(peak)
    return len(ys), np.stack([xs, ys], 1)


def count_corners_rel(gray, rel: float = 0.01) -> int:
    """Cách hay gặp trong tài liệu: ngưỡng 0.01·R.max() rồi gộp điểm liền kề.
    BẪY: ngưỡng tương đối LUÔN ra góc, kể cả hình tròn hoàn hảo (R.max ≈ 0 do sai số số học)."""
    R = cv2.cornerHarris(gray.astype(np.float32), 3, 3, 0.04)
    n, _ = cv2.connectedComponents((R > rel * R.max()).astype(np.uint8))
    return n - 1


# ---------------------------------------------------------------- hình dạng biển từ mask màu
SHAPES = {"triangle": [11, 18, 25, 31], "inv_triangle": [13],
          "circle": [0, 1, 2, 4, 5, 17, 33, 35, 38], "octagon": [14]}
CLASS2SHAPE = {c: s for s, ids in SHAPES.items() for c in ids}
UP, SIGMA, K, BLOCK = 4, 2.0, 0.04, 7          # tham số đếm góc trên bao lồi (đã thử nghiệm)


def sign_contour(rgb: np.ndarray):
    """Mask đỏ hoặc xanh (chọn mask lớn hơn) -> opening -> vùng lớn nhất -> contour ngoài."""
    from b2_color import blue_mask, red_mask
    from b3_preprocess import clean_mask
    r, b = red_mask(rgb), blue_mask(rgb)
    m = clean_mask(r if np.count_nonzero(r) >= np.count_nonzero(b) else b, "open")
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    big = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)


def hull_image(contour, size: int = 48, up: int = UP) -> np.ndarray:
    """Vẽ BAO LỒI của contour, phóng ×up, khử răng cưa. Bao lồi nối liền viền bị đứt
    và bỏ răng cưa pixel — thiếu bước này Harris thấy góc ở khắp nơi."""
    h = cv2.convexHull(contour).astype(np.float32) * up + up / 2
    im = np.zeros((size * up, size * up), np.uint8)
    cv2.fillPoly(im, [np.round(h).astype(np.int32)], 255, lineType=cv2.LINE_AA)
    return im


def synthetic_shape(kind: str, size: int = 48 * UP) -> np.ndarray:
    im = np.zeros((size, size), np.uint8)
    c, r = size // 2, int(size * 0.36)
    if kind == "circle":
        cv2.circle(im, (c, c), r, 255, -1, lineType=cv2.LINE_AA)
        return im
    n = {"triangle": 3, "inv_triangle": 3, "square": 4, "octagon": 8}[kind]
    a0 = {"triangle": -np.pi / 2, "inv_triangle": np.pi / 2, "square": np.pi / 4, "octagon": np.pi / 8}[kind]
    pts = [[c + r * np.cos(a0 + 2 * np.pi * k / n), c + r * np.sin(a0 + 2 * np.pi * k / n)] for k in range(n)]
    cv2.fillPoly(im, [np.round(pts).astype(np.int32)], 255, lineType=cv2.LINE_AA)
    return im


def _shape_response(img_u8: np.ndarray) -> np.ndarray:
    return cv2.cornerHarris(cv2.GaussianBlur(img_u8.astype(np.float32) / 255, (0, 0), SIGMA), BLOCK, 3, K)


R_TRI = float(_shape_response(synthetic_shape("triangle")).max())   # chuẩn hiệu chỉnh ngưỡng
THR_ABS = 0.1 * R_TRI                                                 # ngưỡng TUYỆT ĐỐI


def shape_corners(img_u8: np.ndarray) -> tuple[int, np.ndarray]:
    """Đếm góc Harris trên bóng nhị phân (đã phóng): ngưỡng tuyệt đối 0.1·R_tam_giác_chuẩn."""
    return count_corners(_shape_response(img_u8), THR_ABS, nms=6 * UP + 1)


def poly_vertices(contour, eps: float = 0.04) -> int:
    """Số đỉnh đa giác xấp xỉ (Douglas–Peucker) của bao lồi, ε = 4% chu vi."""
    h = cv2.convexHull(contour)
    return len(cv2.approxPolyDP(h, eps * cv2.arcLength(h, True), True))


def corner_tables(X: np.ndarray, meta: pd.DataFrame):
    syn = pd.DataFrame([{"shape": k, "harris_rel_0.01": count_corners_rel(synthetic_shape(k)),
                         "harris_abs_hull": shape_corners(synthetic_shape(k))[0],
                         "R_max": float(_shape_response(synthetic_shape(k)).max())}
                        for k in ("triangle", "square", "octagon", "circle")])
    rows = []
    for i, x in enumerate(X):
        shp = CLASS2SHAPE[int(meta["class_id"].iat[i])]
        c = sign_contour(x)
        if c is None:
            continue
        edges = cv2.Canny(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), 50, 150)
        rows.append({"shape": shp, "canny_edge_%": 100 * np.count_nonzero(edges) / edges.size,
                     "harris_gray_rel": count_corners_rel(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)),
                     "harris_hull_abs": shape_corners(hull_image(c))[0],
                     "poly_vertices": poly_vertices(c)})
    df = pd.DataFrame(rows)
    g = df.groupby("shape", sort=False)
    tab = g.mean().round(2)
    tab.insert(0, "n", g.size())
    tab["hull_corners=3_%"] = (100 * g["harris_hull_abs"].apply(lambda s: (s == 3).mean())).round(1)
    tab["hull_corners>=2_%"] = (100 * g["harris_hull_abs"].apply(lambda s: (s >= 2).mean())).round(1)
    tab["poly=3_%"] = (100 * g["poly_vertices"].apply(lambda s: (s == 3).mean())).round(1)
    tab["poly>=7_%"] = (100 * g["poly_vertices"].apply(lambda s: (s >= 7).mean())).round(1)
    return syn, tab.reindex(list(SHAPES)).reset_index()


# ================================================================ SIFT
def sift_match(template_rgb: np.ndarray, scene_rgb: np.ndarray, ratio: float = 0.75):
    """SIFT (cv2.SIFT_create, OpenCV ≥ 4.4) + kiểm tra tỉ số Lowe + homography RANSAC."""
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(to_gray(template_rgb), None)
    k2, d2 = sift.detectAndCompute(to_gray(scene_rgb), None)
    good = []
    if d1 is not None and d2 is not None and len(k2) >= 2:
        for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good.append(pair[0])
    H, inl = None, np.zeros(len(good), bool)
    if len(good) >= 4:
        src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            inl = mask.ravel().astype(bool)
    return {"kp_template": len(k1), "kp_scene": len(k2), "good": good, "inliers": inl,
            "H": H, "k1": k1, "k2": k2}


def sift_keypoint_table(X: np.ndarray) -> pd.DataFrame:
    sift = cv2.SIFT_create()
    n = np.array([len(sift.detect(to_gray(x), None)) for x in X])
    return pd.DataFrame([{"image": "GTSRB 48×48", "n_images": len(n), "kp_mean": n.mean(),
                          "kp_median": np.median(n), "kp_min": n.min(), "kp_max": n.max(),
                          "zero_kp_%": 100 * (n == 0).mean(), "lt5_kp_%": 100 * (n < 5).mean()}]).round(2)


# ================================================================ kiểm tra nhanh bằng k-NN
def feature_knn_table(X, y, split) -> pd.DataFrame:
    """k-NN(3) theo track trên từng đặc trưng — chỉ để chắc đặc trưng 'có thông tin'.
    Bảng so sánh bộ phân loại thật là việc của Ngày 4."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from evaluate import metrics
    rows = []
    for name in ("hog", "lbp", "lbp_uniform10", "hsv", "all"):
        F = load_features(name, X)
        tr, te = split["train"], split["test"]
        if name == "all":                               # các khối khác thang -> chuẩn hóa
            sc = StandardScaler().fit(F[tr])
            F = sc.transform(F)
        t0 = time.time()
        pred = KNeighborsClassifier(3).fit(F[tr], y[tr]).predict(F[te])
        rows.append({"feature": name, "dim": F.shape[1], **metrics(y[te], pred),
                     "seconds": round(time.time() - t0, 2)})
    return pd.DataFrame(rows)


# ================================================================ hình
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _pick(X, meta, cid, q=0.75):
    idx = meta.index[meta["class_id"] == cid][:100]
    con = [X[i].std() for i in idx]                # chọn ảnh tương phản khá (bách phân vị q)
    return X[idx[np.argsort(con)[int(q * (len(idx) - 1))]]]


def figure_hog(X, meta):
    from skimage import exposure
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for c, cid in enumerate((2, 18, 14)):
        im = _pick(X, meta, cid)
        f, vis = feat_hog(im, visualize=True)
        axes[0, c].imshow(im)
        axes[0, c].set_title(f"{CLASSES[cid][0]}", fontsize=9)
        axes[1, c].imshow(exposure.rescale_intensity(vis, in_range=(0, vis.max() / 2)), cmap="gray")
        axes[1, c].set_title(f"HOG {f.size} chiều (6×6 ô 8×8)", fontsize=9)
        for k in range(0, 49, 8):
            axes[1, c].axhline(k - 0.5, color="tab:red", lw=0.3)
            axes[1, c].axvline(k - 0.5, color="tab:red", lw=0.3)
    for a in axes.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hog.png", dpi=150)
    plt.close(fig)


def figure_lbp(X, meta):
    plt = _plt()
    im = _pick(X, meta, 2)
    fig = plt.figure(figsize=(13, 5.5))
    ax = [fig.add_subplot(2, 4, k) for k in (1, 2, 3)]
    ax[0].imshow(im)
    ax[0].set_title("Tốc độ 50 (chia 3×3 ô)", fontsize=9)
    ax[1].imshow(lbp_codes(im, method="nri_uniform"), cmap="nipy_spectral")
    ax[1].set_title("Mã LBP nri_uniform (0..58)", fontsize=9)
    ax[2].imshow(lbp_codes(im, method="uniform"), cmap="nipy_spectral")
    ax[2].set_title("Mã LBP 'uniform' (0..9) — bẫy", fontsize=9)
    for a in ax:
        for k in (16, 32):
            a.axhline(k - 0.5, color="w", lw=1)
            a.axvline(k - 0.5, color="w", lw=1)
        a.axis("off")
    axh = fig.add_subplot(2, 1, 2)
    f = feat_lbp(im)
    axh.bar(np.arange(f.size), f, width=1.0, color="k")
    for k in range(1, 9):
        axh.axvline(59 * k - 0.5, color="tab:red", lw=0.8)
    axh.set_xlim(0, f.size)
    axh.set_title("Vector LBP 531 chiều = 9 ô × 59 bin (mỗi ô chuẩn hóa tổng = 1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_lbp.png", dpi=150)
    plt.close(fig)


def figure_corners(X, meta):
    plt = _plt()
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6))
    for c, kind in enumerate(("triangle", "square", "octagon", "circle")):
        S = synthetic_shape(kind)
        n, pts = shape_corners(S)
        axes[0, c].imshow(S, cmap="gray")
        axes[0, c].plot(pts[:, 0], pts[:, 1], "r+", ms=12, mew=2)
        axes[0, c].set_title(f"tổng hợp: {kind}\nHarris tuyệt đối: {n} góc | tương đối: "
                             f"{count_corners_rel(S)}", fontsize=8)
    for c, cid in enumerate((18, 13, 14, 2)):
        idx = [i for i in meta.index[meta["class_id"] == cid][:150]
               if (cc := sign_contour(X[i])) is not None and cv2.contourArea(cv2.convexHull(cc)) > 0.4 * 48 * 48]
        im = X[idx[len(idx) // 2]]                 # ảnh mà mask bắt trọn biển (bao lồi > 40% khung)
        cont = sign_contour(im)
        H = hull_image(cont)
        n, pts = shape_corners(H)
        axes[1, c].imshow(im)
        axes[1, c].set_title(f"{CLASSES[cid][0]}\nHarris gray (0.01·Rmax): "
                             f"{count_corners_rel(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))} góc", fontsize=8)
        axes[2, c].imshow(H, cmap="gray")
        axes[2, c].plot(pts[:, 0], pts[:, 1], "r+", ms=12, mew=2)
        axes[2, c].set_title(f"bao lồi ×{UP}: {n} góc | đa giác {poly_vertices(cont)} đỉnh", fontsize=8)
    for a in axes.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_corners.png", dpi=150)
    plt.close(fig)


def sift_demo(meta) -> pd.DataFrame:
    """Biển mẫu: ảnh GTSRB 'Tốc độ 50' (cạnh ≥ 80 px) NÉT nhất theo phương sai Laplacian
    (ảnh lớn nhất lại bị nhòe chuyển động). Cảnh: street_01.jpg (nếu có) + 1 cảnh đối chứng."""
    plt = _plt()
    cand = meta[(meta["class_id"] == 2) & (meta[["orig_w", "orig_h"]].min(axis=1) >= 80)]
    sharp = [cv2.Laplacian(to_gray(read_rgb(RAW_DIR / f)), cv2.CV_64F).var() for f in cand["file"]]
    tpl = read_rgb(RAW_DIR / cand["file"].iloc[int(np.argmax(sharp))])
    street = ROOT / "data" / "street" / "street_01.jpg"
    scenes = {"street_01.jpg": read_rgb(street)} if street.exists() else {}
    # đối chứng: chính biển mẫu xoay 25°, thu 0.7, đặt vào nền ngẫu nhiên
    h, w = tpl.shape[:2]
    bg = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (2 * h, 2 * w, 3), np.uint8), (9, 9), 3)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 0.7)
    M[:, 2] += (w / 2, h / 2)
    warped = cv2.warpAffine(tpl, M, (2 * w, 2 * h), borderMode=cv2.BORDER_TRANSPARENT, dst=bg.copy())
    scenes["doi_chung_xoay25_scale0.7"] = warped
    rows = []
    fig, axes = plt.subplots(len(scenes), 1, figsize=(10, 4.2 * len(scenes)), squeeze=False)
    for ax, (name, sc) in zip(axes[:, 0], scenes.items()):
        r = sift_match(tpl, sc)
        rows.append({"scene": name, "template_size": f"{w}x{h}", "scene_size": f"{sc.shape[1]}x{sc.shape[0]}",
                     "kp_template": r["kp_template"], "kp_scene": r["kp_scene"],
                     "good_matches_ratio0.75": len(r["good"]), "ransac_inliers": int(r["inliers"].sum()),
                     "homography_found": r["H"] is not None})
        vis = cv2.drawMatches(cv2.cvtColor(tpl, cv2.COLOR_RGB2BGR), r["k1"], cv2.cvtColor(sc, cv2.COLOR_RGB2BGR),
                              r["k2"], [m for m, ok in zip(r["good"], r["inliers"]) if ok] or r["good"], None,
                              matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        if r["H"] is not None:
            box = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), r["H"])
            box[:, 0, 0] += w
            cv2.polylines(vis, [np.int32(box)], True, (0, 0, 255), 2)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}: {r['kp_template']} kp mẫu, {r['kp_scene']} kp cảnh, "
                     f"{len(r['good'])} cặp qua ratio test, {int(r['inliers'].sum())} inlier RANSAC", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_sift.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


# ================================================================ main
def main() -> None:
    X, y, split, meta = load_subset()
    dims = feature_dims_table()
    dims.to_csv(TAB_DIR / "feature_dims.csv", index=False)
    print(dims.to_string(index=False), "\n")

    t0 = time.time()
    for n in ("hog", "lbp", "lbp_uniform10", "hsv"):
        load_features(n, X, recompute=True)
    print(f"Đã cache đặc trưng vào {FEAT_DIR} ({time.time() - t0:.1f}s)\n")
    kn = feature_knn_table(X, y, split)
    kn.to_csv(TAB_DIR / "feature_knn.csv", index=False)
    print(kn.to_string(index=False), "\n")

    syn, cor = corner_tables(X, meta)
    syn.to_csv(TAB_DIR / "corners_synthetic.csv", index=False)
    cor.to_csv(TAB_DIR / "corners_by_shape.csv", index=False)
    print(syn.to_string(index=False), "\n")
    print(cor.to_string(index=False), "\n")

    sk = sift_keypoint_table(X)
    sm = sift_demo(meta)
    sk.to_csv(TAB_DIR / "sift_keypoints.csv", index=False)
    sm.to_csv(TAB_DIR / "sift_match.csv", index=False)
    print(sk.to_string(index=False), "\n")
    print(sm.to_string(index=False))

    figure_hog(X, meta)
    figure_lbp(X, meta)
    figure_corners(X, meta)


if __name__ == "__main__":
    main()
