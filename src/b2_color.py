"""Bài 2 — Không gian màu & biến đổi hình học.

Đầu vào mọi hàm: ảnh RGB uint8 (quy ước repo, xem b1_data.read_rgb).
Vì ảnh đã là RGB nên dùng cv2.COLOR_RGB2HSV — KHÔNG dùng COLOR_BGR2HSV
(dùng nhầm thì kênh R và B đổi chỗ: biển đỏ bị nhận là xanh).

Chạy:
    python src/b2_color.py   # fig_color_masks.png, fig_color_spaces.png, mask_ratio.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import FIG_DIR, TAB_DIR, load_subset  # noqa: E402

# Ngưỡng HSV theo thang OpenCV: H ∈ [0,179] (= độ/2), S,V ∈ [0,255]
# Giáo trình viết H theo độ [0,360) -> chia đôi. Ví dụ đỏ 340°..360° -> 170..179.
RED_LO1, RED_HI1 = (0, 70, 50), (10, 255, 255)      # đỏ đầu vòng Hue: 0°–20°
RED_LO2, RED_HI2 = (170, 70, 50), (179, 255, 255)   # đỏ cuối vòng Hue: 340°–360°
BLUE_LO, BLUE_HI = (100, 80, 40), (130, 255, 255)   # xanh: 200°–260°


# ---------------------------------------------------------------- chuyển đổi màu
def rgb_to_hsv(rgb):  return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
def hsv_to_rgb(hsv):  return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
# Lab uint8: L lưu thành L*255/100, a,b lưu thành a+128, b+128 -> lượng tử 8 bit, KHÔNG
# quay ngược chính xác (lệch tới ~13 mức ở màu bão hòa). Cần chính xác thì đưa vào float32 [0,1].
def rgb_to_lab(rgb):  return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
def lab_to_rgb(lab):  return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
def rgb_to_gray(rgb): return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)  # 0.299R+0.587G+0.114B
def gray_to_rgb(g):   return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


# ---------------------------------------------------------------- mask màu
def red_mask(rgb: np.ndarray) -> np.ndarray:
    """Mask đỏ = OR của HAI khoảng Hue, vì đỏ nằm ở cả hai đầu vòng Hue."""
    hsv = rgb_to_hsv(rgb)
    m1 = cv2.inRange(hsv, RED_LO1, RED_HI1)
    m2 = cv2.inRange(hsv, RED_LO2, RED_HI2)
    return cv2.bitwise_or(m1, m2)


def red_mask_single_range(rgb: np.ndarray) -> np.ndarray:
    """PHIÊN BẢN SAI (để minh họa lỗi kinh điển): chỉ lấy khoảng H ∈ [0,10]."""
    return cv2.inRange(rgb_to_hsv(rgb), RED_LO1, RED_HI1)


def blue_mask(rgb: np.ndarray) -> np.ndarray:
    return cv2.inRange(rgb_to_hsv(rgb), BLUE_LO, BLUE_HI)


def mask_ratio(mask: np.ndarray) -> float:
    """Tỉ lệ điểm ảnh thuộc mask (0..1)."""
    return float(np.count_nonzero(mask)) / mask.size


# ---------------------------------------------------------------- biến đổi hình học
def affine(rgb, angle=0.0, scale=1.0, tx=0.0, ty=0.0):
    """Xoay `angle` độ (ngược chiều kim đồng hồ) + co giãn quanh tâm, rồi tịnh tiến.
    M = [[a, b, (1-a)cx - b*cy + tx], [-b, a, b*cx + (1-a)cy + ty]], a=s·cosθ, b=s·sinθ
    """
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    return cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def flip_h(rgb):
    """Lật ngang. CẨN THẬN: 'Đi bên phải' lật thành 'đi bên trái' -> đổi nghĩa biển!
    Không dùng làm augmentation cho lớp có hướng (33, 38, ...)."""
    return cv2.flip(rgb, 1)


def perspective(rgb, shift=4):
    """Méo phối cảnh nhẹ: kéo 2 góc trên vào trong `shift` pixel."""
    h, w = rgb.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[shift, 0], [w - 1 - shift, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h),
                               borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- figures/bảng
def _pick(meta, class_id, X, q=0.75):
    """Chọn ảnh ĐIỂN HÌNH: ảnh có tỉ lệ màu chủ đạo (đỏ hoặc xanh) ở bách phân vị q
    trong 100 ảnh đầu của lớp (không chọn ảnh đẹp nhất, cũng không chọn ảnh bạc màu)."""
    idx = meta.index[meta["class_id"] == class_id][:100]
    score = np.array([max(mask_ratio(red_mask(X[i])), mask_ratio(blue_mask(X[i]))) for i in idx])
    return X[idx[np.argsort(score)[int(q * (len(idx) - 1))]]]


def make_figures(X, meta) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    up = lambda im: cv2.resize(im, (192, 192), interpolation=cv2.INTER_NEAREST)
    picks = [(2, "Tốc độ 50 (viền đỏ)"), (38, "Đi bên phải (xanh)"), (14, "STOP (nền đỏ)")]

    # Hình 1: 3 lớp × 4 ô: RGB | Gray | mask đỏ | mask xanh
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8))
    for r, (cid, title) in enumerate(picks):
        im = _pick(meta, cid, X)
        panels = [(up(im), None, f"{title}\nRGB"), (up(rgb_to_gray(im)), "gray", "Gray"),
                  (up(red_mask(im)), "gray", f"Mask đỏ ({mask_ratio(red_mask(im)):.0%})"),
                  (up(blue_mask(im)), "gray", f"Mask xanh ({mask_ratio(blue_mask(im)):.0%})")]
        for c, (p, cmap, t) in enumerate(panels):
            axes[r, c].imshow(p, cmap=cmap, vmin=0, vmax=255)
            axes[r, c].set_title(t, fontsize=9)
            axes[r, c].axis("off")
    fig.suptitle("Tách màu bằng ngưỡng HSV (đỏ = 2 khoảng Hue OR lại)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_color_masks.png", dpi=150)
    plt.close(fig)

    # Hình 2: các kênh HSV / Lab của STOP + lỗi 1 khoảng Hue + biến đổi hình học
    im = _pick(meta, 14, X)
    hsv, lab = rgb_to_hsv(im), rgb_to_lab(im)
    panels = [(im, None, "RGB"), (hsv[..., 0], "hsv", "H [0,179]"), (hsv[..., 1], "gray", "S"),
              (hsv[..., 2], "gray", "V"), (lab[..., 0], "gray", "L"), (lab[..., 1], "RdYlGn_r", "a (lục↔đỏ)"),
              (lab[..., 2], "coolwarm", "b (lam↔vàng)"), (red_mask_single_range(im), "gray", "SAI: đỏ 1 khoảng"),
              (red_mask(im), "gray", "ĐÚNG: đỏ 2 khoảng"), (affine(im, 15, 0.9), None, "Xoay 15°, s=0.9"),
              (perspective(im, 6), None, "Phối cảnh"), (flip_h(_pick(meta, 38, X)), None, "Lật 'Đi bên phải' → đổi nghĩa!")]
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    for ax, (p, cmap, t) in zip(axes.flat, panels):
        ax.imshow(up(p), cmap=cmap)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_color_spaces.png", dpi=150)
    plt.close(fig)


def mask_ratio_table(X, meta) -> pd.DataFrame:
    """Tỉ lệ đỏ/xanh trung bình theo lớp: kiểm định định lượng ngưỡng HSV."""
    meta = meta.copy()
    meta["red"] = [mask_ratio(red_mask(x)) for x in X]
    meta["red_1range"] = [mask_ratio(red_mask_single_range(x)) for x in X]
    meta["blue"] = [mask_ratio(blue_mask(x)) for x in X]
    tab = meta.groupby(["label", "class_id", "name", "group"])[["red", "red_1range", "blue"]] \
        .mean().round(4).reset_index()
    tab["red_lost_by_1range"] = (1 - tab["red_1range"] / tab["red"].clip(lower=1e-9)).round(3)
    return tab


def main() -> None:
    X, y, split, meta = load_subset()
    make_figures(X, meta)
    tab = mask_ratio_table(X, meta)
    tab.to_csv(TAB_DIR / "mask_ratio.csv", index=False)
    print(tab.to_string(index=False))
    print("\nTheo nhóm:\n", tab.groupby("group")[["red", "red_1range", "blue"]].mean().round(3))


if __name__ == "__main__":
    main()
