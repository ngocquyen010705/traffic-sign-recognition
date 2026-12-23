"""Bài 3 (phần 1) — Xử lý điểm ảnh: gamma, cân bằng histogram, CLAHE, chuẩn hóa độ sáng.

QUY ƯỚC GAMMA CỦA REPO NÀY:  g = f ** gamma_exponent   (f, g chuẩn hóa về [0,1])
    gamma_exponent > 1  -> ảnh TỐI đi    (0.25**2   = 0.0625)
    gamma_exponent < 1  -> ảnh SÁNG lên  (0.25**0.5 = 0.5)
Tài liệu khác viết "hiệu chỉnh gamma" g = f^(1/γ): khi đó γ > 1 lại làm SÁNG.
Đổi qua lại: gamma_exponent = 1/γ.

Ảnh màu: KHÔNG cân bằng từng kênh R,G,B riêng (lệch màu). Chỉ xử lý kênh độ sáng
L (Lab) hoặc V (HSV), giữ nguyên kênh màu, rồi ghép lại.

Chạy:
    python src/b3_preprocess.py   # brightness_std.csv + fig_preprocess.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import FIG_DIR, TAB_DIR, load_subset  # noqa: E402


def to_float01(img: np.ndarray) -> np.ndarray:
    """uint8 -> float32 [0,1]. astype TRƯỚC rồi mới chia (tránh mọi kiểu chia nguyên)."""
    return img.astype(np.float32) / 255.0


def to_uint8(f: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- gamma
def gamma_correct(img: np.ndarray, gamma_exponent: float) -> np.ndarray:
    """g = f ** gamma_exponent (dạng f^γ: số mũ >1 làm tối, <1 làm sáng). Dùng LUT 256 phần tử."""
    lut = to_uint8((np.arange(256, dtype=np.float32) / 255.0) ** gamma_exponent)
    return cv2.LUT(img, lut)


def auto_gamma(rgb: np.ndarray, target: float = 0.5) -> np.ndarray:
    """Chọn gamma_exponent để độ sáng trung bình (kênh V) về `target`:
    mean**e = target  ->  e = log(target)/log(mean). Áp lên V, giữ H,S."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = np.clip(to_float01(hsv[..., 2]).mean(), 1e-3, 0.999)
    hsv[..., 2] = gamma_correct(hsv[..., 2], np.log(target) / np.log(m))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ---------------------------------------------------------------- histogram
def _on_luma(rgb: np.ndarray, fn, space: str = "lab") -> np.ndarray:
    """Áp `fn` (uint8 2D -> uint8 2D) lên kênh độ sáng L hoặc V, giữ kênh màu."""
    if space == "lab":
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        x[..., 0] = fn(x[..., 0])
        return cv2.cvtColor(x, cv2.COLOR_LAB2RGB)
    if space == "hsv":
        x = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        x[..., 2] = fn(x[..., 2])
        return cv2.cvtColor(x, cv2.COLOR_HSV2RGB)
    raise ValueError(space)


def equalize_color(rgb: np.ndarray, space: str = "lab") -> np.ndarray:
    """Cân bằng histogram toàn cục trên L (hoặc V). T(k) = round(255·CDF(k))."""
    return _on_luma(rgb, cv2.equalizeHist, space)


def equalize_per_channel_WRONG(rgb: np.ndarray) -> np.ndarray:
    """SAI — chỉ để minh họa: cân bằng R,G,B độc lập -> lệch màu."""
    return np.dstack([cv2.equalizeHist(rgb[..., c]) for c in range(3)])


def clahe_color(rgb: np.ndarray, clip_limit: float = 2.0, tile: int = 4,
                space: str = "lab") -> np.ndarray:
    """CLAHE trên L. Ảnh 48x48, tile=4 -> ô 12x12 px. clip_limit chặn khuếch đại nhiễu."""
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return _on_luma(rgb, cl.apply, space)


def normalize_brightness(rgb: np.ndarray, target_mean: float = 128.0,
                         target_std: float = 50.0) -> np.ndarray:
    """Chuẩn hóa tuyến tính kênh L: L' = (L - μ)/σ · target_std + target_mean."""
    def fn(L):
        Lf = L.astype(np.float32)
        Lf = (Lf - Lf.mean()) / max(Lf.std(), 1.0) * target_std + target_mean
        return np.clip(np.rint(Lf), 0, 255).astype(np.uint8)
    return _on_luma(rgb, fn, "lab")


METHODS = {
    "goc": lambda im: im,
    "gamma_e0.5 (sang len)": lambda im: gamma_correct(im, 0.5),
    "gamma_e2.0 (toi di)": lambda im: gamma_correct(im, 2.0),
    "auto_gamma": auto_gamma,
    "equalize_L": equalize_color,
    "clahe_L": clahe_color,
    "normalize_L": normalize_brightness,
}


def luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def brightness_table(X: np.ndarray) -> pd.DataFrame:
    """Với mỗi phương pháp:
    - std_between: độ lệch chuẩn GIỮA các ảnh của độ sáng trung bình mỗi ảnh
                   (nhỏ = các ảnh sáng đồng đều -> mục tiêu chính)
    - mean_contrast: trung bình độ lệch chuẩn TRONG ảnh (độ tương phản)
    - mean_brightness, hue_shift (thay đổi màu, đo bằng ΔE trung bình trên kênh a,b của Lab)
    """
    rows = []
    lab0 = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32) for x in X])
    for name, fn in METHODS.items():
        Y = np.stack([fn(x) for x in X])
        L = np.stack([luma(y) for y in Y])                     # (N,48,48)
        per_img_mean = L.reshape(len(L), -1).mean(1)
        per_img_std = L.reshape(len(L), -1).std(1)
        lab = np.stack([cv2.cvtColor(y, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32) for y in Y])
        rows.append({"method": name,
                     "mean_brightness": per_img_mean.mean(),
                     "std_between": per_img_mean.std(),
                     "mean_contrast": per_img_std.mean(),
                     "color_shift_ab": np.sqrt(((lab - lab0) ** 2).sum(-1)).mean()})
    out = pd.DataFrame(rows).astype({k: float for k in rows[0] if k != "method"}).round(2)
    base = out.loc[0, "std_between"]
    out["std_between_vs_goc_%"] = (100 * (out["std_between"] / base - 1)).round(1)
    return out


def make_figure(X: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    im = X[np.argsort([x.mean() for x in X])[len(X) // 50]]   # ảnh rất tối (bách phân vị 2%)
    panels = [("Gốc (tối)", im), ("gamma e=0.5", gamma_correct(im, 0.5)),
              ("equalize R,G,B riêng (SAI)", equalize_per_channel_WRONG(im)),
              ("equalize kênh L", equalize_color(im)), ("CLAHE kênh L", clahe_color(im)),
              ("normalize L", normalize_brightness(im))]
    fig, axes = plt.subplots(2, len(panels), figsize=(16, 5.5))
    for c, (t, p) in enumerate(panels):
        axes[0, c].imshow(cv2.resize(p, (192, 192), interpolation=cv2.INTER_NEAREST))
        axes[0, c].set_title(t, fontsize=9)
        axes[0, c].axis("off")
        axes[1, c].hist(luma(p).ravel(), bins=64, range=(0, 255), color="k")
        axes[1, c].set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_preprocess.png", dpi=150)
    plt.close(fig)


# =====================================================================================
# PHẦN 2 (Ngày 2) — Lọc không gian, miền tần số, hình thái học
# =====================================================================================

# ---------------------------------------------------------------- tích chập / tương quan
def my_conv2d(img: np.ndarray, k, mode: str = "conv") -> np.ndarray:
    """Tích chập / tương quan 2D bằng vòng lặp (để HỌC — trong pipeline dùng cv2).

    mode='conv': xoay kernel 180° (lật dọc + lật ngang) rồi áp -> tích chập đúng định nghĩa
                 g(x,y) = Σ_s Σ_t k(s,t) · f(x−s, y−t)
    mode='corr': áp kernel trực tiếp -> tương quan, CHÍNH LÀ điều cv2.filter2D làm
                 g(x,y) = Σ_s Σ_t k(s,t) · f(x+s, y+t)
    Biên: numpy 'reflect' (dcb|abcd|cba) == cv2.BORDER_REFLECT_101 (mặc định của filter2D).
    Ảnh màu: áp riêng từng kênh. Trả float32 (không cắt về [0,255]).
    """
    k = np.asarray(k, np.float32)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError("kernel phải là ma trận 2D kích thước lẻ (có điểm tâm)")
    if mode not in ("conv", "corr"):
        raise ValueError(mode)
    if img.ndim == 3:
        return np.dstack([my_conv2d(img[..., c], k, mode) for c in range(img.shape[2])])
    if mode == "conv":
        k = k[::-1, ::-1]                        # xoay 180° = flipud + fliplr
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    pad = np.pad(img.astype(np.float32), ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros(img.shape, np.float32)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.sum(pad[i:i + kh, j:j + kw] * k)
    return out


KERNELS = {   # tổng = 1 toàn dương -> làm mờ; tổng = 0 -> tìm biên; tổng = 1 có âm -> làm sắc
    "mean3":     np.ones((3, 3), np.float32) / 9,
    "gauss3":    np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16,
    "sobel_x":   np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
    "prewitt_y": np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32),
    "laplace4":  np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32),
    "sharpen":   np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
    "random5x5": np.random.default_rng(0).normal(size=(5, 5)).astype(np.float32),
}


def conv_check_table(gray: np.ndarray) -> pd.DataFrame:
    """Đối chiếu my_conv2d với OpenCV/SciPy cho từng kernel."""
    from scipy import ndimage
    g = gray.astype(np.float32)
    rows = []
    for name, k in KERNELS.items():
        corr, conv = my_conv2d(g, k, "corr"), my_conv2d(g, k, "conv")
        rows.append({
            "kernel": name, "sum": float(k.sum()),
            "symmetric_180": bool(np.allclose(k, k[::-1, ::-1])),
            "maxdiff_corr_vs_filter2D": float(np.abs(corr - cv2.filter2D(g, -1, k)).max()),
            "maxdiff_conv_vs_scipy_convolve": float(np.abs(conv - ndimage.convolve(g, k, mode="mirror")).max()),
            "maxdiff_conv_vs_corr": float(np.abs(conv - corr).max()),
            "conv_equals_minus_corr": bool(np.allclose(conv, -corr, atol=1e-3)),
        })
    return pd.DataFrame(rows).round(5)


# ---------------------------------------------------------------- nhiễu + bộ lọc khử nhiễu
def add_gaussian_noise(img: np.ndarray, sigma: float, rng) -> np.ndarray:
    """Nhiễu cộng Gauss N(0, σ²) trên thang 0..255, rồi cắt về uint8."""
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, rng) -> np.ndarray:
    """Nhiễu muối tiêu: tỉ lệ `amount` điểm ảnh bị thay bằng 0 (tiêu) hoặc 255 (muối),
    cả 3 kênh cùng lúc (điểm chết của cảm biến)."""
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


NOISES = [("gaussian", 10), ("gaussian", 20), ("gaussian", 30),
          ("salt_pepper", 0.02), ("salt_pepper", 0.05), ("salt_pepper", 0.10)]

DENOISERS = {
    "none":      lambda im: im,
    "mean3":     lambda im: cv2.blur(im, (3, 3)),
    "mean5":     lambda im: cv2.blur(im, (5, 5)),
    "gauss5_s1": lambda im: cv2.GaussianBlur(im, (5, 5), 1.0),
    "median3":   lambda im: cv2.medianBlur(im, 3),     # ksize lẻ; ảnh uint8
    "median5":   lambda im: cv2.medianBlur(im, 5),
    "bilateral": lambda im: cv2.bilateralFilter(im, 5, 50, 5),   # d=5, σ_màu=50, σ_không gian=5
}


def denoise_table(X: np.ndarray, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """PSNR/SSIM trung bình trên n ảnh, cho mọi (loại nhiễu × mức × bộ lọc).
    Ảnh GTSRB gốc được coi là ảnh 'sạch' tham chiếu."""
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    rng = np.random.default_rng(seed)
    clean = X[rng.choice(len(X), n, replace=False)]
    rows = []
    for noise, level in NOISES:
        add = add_gaussian_noise if noise == "gaussian" else add_salt_pepper
        noisy = [add(im, level, rng) for im in clean]
        for fname, fn in DENOISERS.items():
            p, s = [], []
            for c, nz in zip(clean, noisy):
                d = fn(nz)
                p.append(psnr(c, d, data_range=255))
                s.append(ssim(c, d, data_range=255, channel_axis=-1))
            rows.append({"noise": noise, "level": level, "filter": fname,
                         "psnr": np.mean(p), "ssim": np.mean(s)})
    df = pd.DataFrame(rows)
    base = df[df["filter"] == "none"].set_index(["noise", "level"])
    df["psnr_gain"] = df["psnr"] - df.set_index(["noise", "level"]).index.map(base["psnr"])
    return df.round(3)


def best_filter_table(den: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (noise, level), g in den.groupby(["noise", "level"], sort=False):
        bp, bs = g.loc[g["psnr"].idxmax()], g.loc[g["ssim"].idxmax()]
        rows.append({"noise": noise, "level": level,
                     "best_psnr": bp["filter"], "psnr": bp["psnr"],
                     "best_ssim": bs["filter"], "ssim": bs["ssim"],
                     "psnr_none": g.loc[g["filter"] == "none", "psnr"].item()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- miền tần số
def dft_shifted(gray: np.ndarray) -> np.ndarray:
    """F đã fftshift: thành phần DC (tần số 0) nằm ở tâm (h//2, w//2)."""
    return np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))


def log_spectrum(gray: np.ndarray) -> np.ndarray:
    """Phổ biên độ thang log: log(1 + |F|). Không log thì chỉ thấy 1 chấm sáng ở tâm."""
    return np.log1p(np.abs(dft_shifted(gray)))


def freq_mask(shape, kind: str, d0: float) -> np.ndarray:
    """Mặt nạ H(u,v) đặt tâm tại (h//2, w//2) — dùng cho phổ ĐÃ fftshift.
    D(u,v) = khoảng cách tới tâm.  ideal_lp: D ≤ D0;  gauss_lp: exp(−D²/(2·D0²));  hp = 1 − lp."""
    h, w = shape
    v, u = np.ogrid[:h, :w]
    D = np.sqrt((v - h // 2) ** 2 + (u - w // 2) ** 2)
    lp = {"ideal": (D <= d0).astype(np.float64), "gauss": np.exp(-(D ** 2) / (2.0 * d0 ** 2))}
    typ, band = kind.split("_")
    return lp[typ] if band == "lp" else 1.0 - lp[typ]


def freq_filter(gray: np.ndarray, kind: str, d0: float) -> np.ndarray:
    """Lọc trong miền tần số: fftshift -> nhân mặt nạ -> ifftshift -> ifft2 -> lấy phần thực."""
    G = dft_shifted(gray) * freq_mask(gray.shape, kind, d0)
    return np.real(np.fft.ifft2(np.fft.ifftshift(G)))


def freq_filter_BUG_no_fftshift(gray, kind, d0):
    """SAI: quên fftshift -> DC ở GÓC, mặt nạ tròn ở tâm lại giữ đúng các tần số CAO NHẤT."""
    G = np.fft.fft2(gray.astype(np.float64)) * freq_mask(gray.shape, kind, d0)
    return np.real(np.fft.ifft2(G))


def freq_filter_BUG_no_ifftshift(gray, kind, d0):
    """SAI: quên ifftshift trước ifft2. Với kích thước chẵn, kết quả = ảnh đúng × (−1)^(x+y):
    phần thực thành BÀN CỜ đổi dấu (trị tuyệt đối vẫn ra ảnh đúng)."""
    G = dft_shifted(gray) * freq_mask(gray.shape, kind, d0)
    return np.real(np.fft.ifft2(G))


def ringing_table(size: int = 128, d0s=(8, 16, 32)) -> pd.DataFrame:
    """Hiện tượng Gibbs: ảnh bậc thang (trái 0.2 | phải 0.8), đo vọt lố quanh cạnh giữa."""
    img = np.full((size, size), 0.2)
    img[:, size // 2:] = 0.8
    row = slice(size // 2 - 2, size // 2 + 3)
    zone = slice(size // 4, 3 * size // 4)           # chỉ xét quanh cạnh giữa (DFT coi ảnh tuần hoàn)
    rows = []
    for d0 in d0s:
        for typ in ("ideal", "gauss"):
            out = freq_filter(img, f"{typ}_lp", d0)[row, zone]
            rows.append({"filter": f"{typ}_lp", "D0": d0,
                         "overshoot_%": 100 * (out.max() - 0.8) / 0.6,
                         "undershoot_%": 100 * (0.2 - out.min()) / 0.6})
    return pd.DataFrame(rows).round(2)


# ---------------------------------------------------------------- Otsu + hình thái học
def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu tự cài: chọn t cực đại phương sai giữa hai lớp
    σ_B²(t) = [μ_T·ω(t) − μ(t)]² / [ω(t)·(1 − ω(t))],  lớp 0 = {≤ t}, lớp 1 = {> t}."""
    p = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p /= p.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.argmax(np.nan_to_num(sb)))


SE3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))    # dạng chữ thập 3x3

MORPH_OPS = {
    "raw":        lambda m: m,
    "erode":      lambda m: cv2.erode(m, SE3),
    "open":       lambda m: cv2.morphologyEx(m, cv2.MORPH_OPEN, SE3),
    "open+close": lambda m: cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, SE3),
                                             cv2.MORPH_CLOSE, SE3),
}


def clean_mask(mask: np.ndarray, op: str = "open") -> np.ndarray:
    return MORPH_OPS[op](mask)


def component_stats(mask: np.ndarray) -> tuple[int, int]:
    """(số vùng liên thông 8-lân cận, diện tích vùng lớn nhất)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    return n - 1, int(areas.max()) if len(areas) else 0


def morph_table(X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch mask HSV Ngày 1. Biển xanh dùng mask xanh, các nhóm khác dùng mask đỏ.
    'junk' = mọi vùng trừ vùng lớn nhất. main_area_kept = diện tích vùng chính sau / trước."""
    from b2_color import blue_mask, red_mask
    rows = []
    for i, x in enumerate(X):
        grp = meta["group"].iat[i]
        m0 = blue_mask(x) if grp == "blue_circle" else red_mask(x)
        n0, a0 = component_stats(m0)
        if a0 == 0:
            continue
        for op, fn in MORPH_OPS.items():
            m = fn(m0)
            n, a = component_stats(m)
            rows.append({"group": grp, "op": op, "components": n, "junk": max(n - 1, 0),
                         "main_area_kept": a / a0, "pixels_kept": np.count_nonzero(m) / np.count_nonzero(m0)})
    df = pd.DataFrame(rows)
    out = df.groupby(["group", "op"], sort=False).mean(numeric_only=True).reset_index()
    allg = df.groupby("op", sort=False).mean(numeric_only=True).reset_index()
    allg.insert(0, "group", "ALL")
    out = pd.concat([allg, out], ignore_index=True)
    raw = out[out["op"] == "raw"].set_index("group")["junk"]
    out["junk_reduction_%"] = 100 * (1 - out["junk"] / out["group"].map(raw))
    for c in ("main_area_kept", "pixels_kept"):
        out[c] = 100 * out[c]
    return out.rename(columns={"main_area_kept": "main_area_kept_%", "pixels_kept": "pixels_kept_%"}).round(2)


# ---------------------------------------------------------------- preprocess(img, cfg)
DEFAULT_CFG = {
    "denoise": None,          # None | khóa của DENOISERS: 'median3', 'gauss5_s1', 'bilateral', ...
    "gamma_exponent": None,   # None | số mũ trong g = f**gamma_exponent (>1 tối, <1 sáng)
    "auto_gamma": False,      # True -> đưa độ sáng trung bình (kênh V) về 0.5
    "contrast": None,         # None | 'equalize' | 'clahe' | 'normalize'   (đều trên kênh L)
}
CONTRAST = {"equalize": equalize_color, "clahe": clahe_color, "normalize": normalize_brightness}


def preprocess(img: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Tiền xử lý có cờ bật/tắt từng bước. RGB uint8 vào -> RGB uint8 ra.
    Thứ tự: khử nhiễu -> gamma -> tương phản. Khử nhiễu TRƯỚC vì cân bằng/CLAHE
    khuếch đại cả nhiễu. cfg rỗng = không làm gì (ảnh trả về y nguyên)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    unknown = set(cfg) - set(DEFAULT_CFG)
    if unknown:
        raise KeyError(f"khóa cfg không hợp lệ: {unknown}")
    out = img
    if cfg["denoise"]:
        out = DENOISERS[cfg["denoise"]](out)
    if cfg["gamma_exponent"] is not None:
        out = gamma_correct(out, cfg["gamma_exponent"])
    if cfg["auto_gamma"]:
        out = auto_gamma(out)
    if cfg["contrast"]:
        out = CONTRAST[cfg["contrast"]](out)
    return out


# ---------------------------------------------------------------- figures Ngày 2
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figure_denoise(X: np.ndarray) -> None:
    plt = _plt()
    rng = np.random.default_rng(1)
    im = X[np.argsort([x.std() for x in X])[-len(X) // 3]]
    noisy = {"Gauss σ=20": add_gaussian_noise(im, 20, rng), "Muối tiêu 5%": add_salt_pepper(im, 0.05, rng)}
    filt = ["none", "mean3", "gauss5_s1", "median3", "bilateral"]
    fig, axes = plt.subplots(2, len(filt) + 1, figsize=(13, 4.8))
    for r, (nn, nz) in enumerate(noisy.items()):
        axes[r, 0].imshow(cv2.resize(im, (144, 144), interpolation=cv2.INTER_NEAREST))
        axes[r, 0].set_title("Sạch", fontsize=9)
        for c, f in enumerate(filt, 1):
            d = DENOISERS[f](nz)
            from skimage.metrics import peak_signal_noise_ratio as psnr
            axes[r, c].imshow(cv2.resize(d, (144, 144), interpolation=cv2.INTER_NEAREST))
            axes[r, c].set_title(f"{nn if f == 'none' else f}\nPSNR {psnr(im, d, data_range=255):.1f} dB", fontsize=9)
    for a in axes.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_denoise.png", dpi=150)
    plt.close(fig)


def _demo_gray(meta: pd.DataFrame, size: int = 128) -> np.ndarray:
    """Ảnh xám 128x128 cho minh họa DFT: lấy ảnh GTSRB gốc độ phân giải cao nhất trong tập con."""
    from b1_data import RAW_DIR, read_rgb
    big = meta.assign(s=meta[["orig_w", "orig_h"]].min(axis=1))
    big = big[big["class_id"] == 14].sort_values("s").iloc[-1]       # biển STOP nét nhất
    im = read_rgb(RAW_DIR / big["file"])
    return cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (size, size), interpolation=cv2.INTER_AREA)


def figure_dft(gray: np.ndarray, d0: float = 12) -> None:
    plt = _plt()
    hp = lambda a: np.clip(np.abs(a), 0, None)
    panels = [
        (gray, "Ảnh gốc", "gray"), (log_spectrum(gray), "log(1+|F|) đã fftshift", "magma"),
        (np.log1p(np.abs(np.fft.fft2(gray))), "log(1+|F|) CHƯA shift\n(DC ở 4 góc)", "magma"),
        (freq_mask(gray.shape, "ideal_lp", d0), f"Mặt nạ ideal LP D0={d0}", "gray"),
        (freq_filter(gray, "ideal_lp", d0), "Ideal LP → gợn sóng (Gibbs)", "gray"),
        (freq_filter(gray, "gauss_lp", d0), "Gauss LP → mờ, không gợn", "gray"),
        (hp(freq_filter(gray, "ideal_hp", d0)), "|Ideal HP|", "gray"),
        (hp(freq_filter(gray, "gauss_hp", d0)), "|Gauss HP| → biên", "gray"),
        (freq_filter_BUG_no_fftshift(gray, "gauss_lp", d0), "SAI: quên fftshift\n(giữ tần số cao)", "gray"),
        (freq_filter_BUG_no_ifftshift(gray, "gauss_lp", d0), "SAI: quên ifftshift\n(bàn cờ ±)", "gray"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6))
    for a, (p, t, cm) in zip(axes.flat, panels):
        a.imshow(p, cmap=cm)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_dft.png", dpi=150)
    plt.close(fig)

    # lát cắt ngang qua cạnh bậc thang: ringing nhìn thấy rõ
    step = np.full((128, 128), 0.2)
    step[:, 64:] = 0.8
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(step[64, 32:96], "k--", label="gốc")
    ax.plot(freq_filter(step, "ideal_lp", 16)[64, 32:96], label="ideal LP D0=16")
    ax.plot(freq_filter(step, "gauss_lp", 16)[64, 32:96], label="Gauss LP D0=16")
    ax.legend(fontsize=8)
    ax.set_title("Lát cắt qua cạnh: ideal LP vọt lố và gợn sóng (Gibbs), Gauss thì không")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ringing.png", dpi=150)
    plt.close(fig)


def figure_morph(X: np.ndarray, meta: pd.DataFrame) -> None:
    from b2_color import blue_mask, red_mask
    plt = _plt()
    up = lambda m: cv2.resize(m, (144, 144), interpolation=cv2.INTER_NEAREST)
    picks = []
    for cid in (2, 14, 38):             # tốc độ 50 (viền mảnh), STOP (nền đặc), đi bên phải (xanh)
        idx = meta.index[meta["class_id"] == cid][:200]
        fn = blue_mask if cid == 38 else red_mask
        st = np.array([component_stats(fn(X[i])) for i in idx])
        ok = idx[st[:, 1] >= 300]                 # chỉ xét ảnh mà mask bắt được biển (vùng chính ≥ 300 px)
        junk = st[st[:, 1] >= 300, 0]
        picks.append((X[ok[np.argsort(junk)[int(0.8 * (len(ok) - 1))]]], fn))   # nhiều rác (bách phân vị 80)
    fig, axes = plt.subplots(3, 6, figsize=(14, 7.5))
    for r, (im, fn) in enumerate(picks):
        m0 = fn(im)
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        t = otsu_threshold(g)
        panels = [(up(im), "RGB")] + [(up(MORPH_OPS[op](m0)), op) for op in MORPH_OPS] + \
                 [(up(((g > t) * 255).astype(np.uint8)), f"Otsu gray t={t}")]
        for c, (p, title) in enumerate(panels):
            if 1 <= c <= 4:
                n, a = component_stats(MORPH_OPS[title](m0))
                title = f"{title}\n{n} vùng, vùng chính {a}px"
            axes[r, c].imshow(p, cmap=None if c == 0 else "gray")
            axes[r, c].set_title(title, fontsize=8)
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_morph.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main_day1(X) -> None:
    tab = brightness_table(X)
    tab.to_csv(TAB_DIR / "brightness_std.csv", index=False)
    print(tab.to_string(index=False))
    make_figure(X)


def main_day2(X, meta) -> None:
    g = cv2.cvtColor(X[0], cv2.COLOR_RGB2GRAY)
    cc = conv_check_table(g)
    cc.to_csv(TAB_DIR / "conv_check.csv", index=False)
    print(cc.to_string(index=False), "\n")

    den = denoise_table(X)
    den.to_csv(TAB_DIR / "denoise.csv", index=False)
    best = best_filter_table(den)
    best.to_csv(TAB_DIR / "denoise_best.csv", index=False)
    print(den.pivot_table(index="filter", columns=["noise", "level"], values="psnr", sort=False).round(2), "\n")
    print(best.to_string(index=False), "\n")
    figure_denoise(X)

    rt = ringing_table()
    rt.to_csv(TAB_DIR / "ringing.csv", index=False)
    print(rt.to_string(index=False), "\n")
    figure_dft(_demo_gray(meta))

    mt = morph_table(X, meta)
    mt.to_csv(TAB_DIR / "morph.csv", index=False)
    print(mt.to_string(index=False))
    figure_morph(X, meta)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, choices=(1, 2), help="chỉ chạy phần của ngày này")
    a = ap.parse_args()
    X, y, split, meta = load_subset()
    if a.day in (None, 1):
        main_day1(X)
    if a.day in (None, 2):
        main_day2(X, meta)


if __name__ == "__main__":
    main()
