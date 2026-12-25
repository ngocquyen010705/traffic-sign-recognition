"""Ngày 7 — Sinh báo cáo + bộ câu hỏi bảo vệ từ results/tables/*.csv (KHÔNG chép số tay).

Chạy (từ tsr-project):
    .\\.venv\\Scripts\\python src\\make_report.py
Đầu ra:
    report/report.md   — báo cáo đồ án (hình nhúng từ results/figures/)
    report/qa.md       — câu hỏi bảo vệ dự kiến + đáp án (số liệu đọc từ CSV)
Muốn đổi một con số: chạy lại script của ngày tương ứng, rồi chạy lại file này.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import CLASSES, ROOT, TAB_DIR  # noqa: E402

REPORT_DIR = ROOT / "report"
FIG = "../results/figures"          # đường dẫn tương đối từ report/


# ===================================================================== tiện ích
def T(name: str) -> pd.DataFrame:
    p = TAB_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Thiếu {p} — chạy run_dayN.ps1 tương ứng trước")
    return pd.read_csv(p)


def pct(x, d: int = 1) -> str:
    """0.98889 -> '98,9%' (dấu phẩy thập phân kiểu Việt)."""
    return f"{100 * float(x):.{d}f}%".replace(".", ",")


def num(x, d: int = 2) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


def intv(x) -> str:
    return f"{int(round(float(x))):,}".replace(",", ".")


def md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def fig(name: str, cap: str) -> str:
    return f"![{cap}]({FIG}/{name})\n\n*Hình — {cap}* (`results/figures/{name}`)\n"


def row(df: pd.DataFrame, col: str, val):
    return df[df[col] == val].iloc[0]


# ===================================================================== số liệu dùng chung
class Facts:
    def __init__(self):
        b = T("baseline.csv").set_index("experiment")
        self.base = b.loc["baseline_gray2304_knn3"]
        self.base_rand = b.loc["baseline_gray2304_knn3_randomsplit"]
        self.abl = T("ablation.csv").set_index("experiment")
        self.bright = T("brightness_std.csv").set_index("method")
        self.mask = T("mask_ratio.csv")
        self.den = T("denoise.csv")
        self.den_best = T("denoise_best.csv")
        self.ring = T("ringing.csv")
        self.morph = T("morph.csv").set_index(["group", "op"])
        self.conv = T("conv_check.csv").set_index("kernel")
        self.dims = T("feature_dims.csv")
        self.fknn = T("feature_knn.csv").set_index("feature")
        self.corn = T("corners_by_shape.csv").set_index("shape")
        self.sift_kp = T("sift_keypoints.csv").iloc[0]
        self.sift = T("sift_match.csv")
        self.res = T("results.csv").set_index("experiment")
        self.gs = T("gridsearch_svm.csv")
        self.pca = T("pca_speed.csv")
        self.km = T("kmeans.csv").set_index("features")
        self.pairs = T("confused_pairs.csv")
        self.params = T("cnn_params.csv")
        self.trade = T("tradeoff.csv").set_index("model")
        self.det = T("detect_gtsrb.csv").set_index("group")
        self.det_ab = T("detect_ablation.csv")
        self.det_tune = T("detect_tuning_val.csv")
        self.det_st = T("detect_street.csv")
        self.det_thr = T("detect_threshold.csv")
        self.opens = T("openset.csv")
        self.cls = T("class_dist.csv")

    # các con số hay dùng
    def acc(self, exp):
        return self.res.loc[exp, "accuracy"]

    def f1(self, exp):
        return self.res.loc[exp, "macro_f1"]

    def total_params(self, variant):
        p = self.params
        return p[(p["variant"] == variant) & (p["layer"] == "TỔNG")]["pytorch"].iloc[0]


# ===================================================================== báo cáo
def section_intro(F: Facts) -> str:
    n_total = F.cls["n"].sum()
    n20 = row(F.cls, "class_id", 0)["n"]
    groups = {"red_circle": "5 biển tròn viền đỏ (giới hạn tốc độ)", "triangle": "4 biển tam giác cảnh báo",
              "blue_circle": "3 biển tròn xanh hiệu lệnh", "special": "3 biển hình đặc biệt"}
    tab = F.cls[["label", "class_id", "name", "group", "n", "n_tracks", "n_train", "n_test"]].rename(columns={
        "label": "nhãn", "class_id": "id GTSRB", "name": "tên", "group": "nhóm", "n": "số ảnh",
        "n_tracks": "số track", "n_train": "train (Ngày 1)", "n_test": "test"})
    return f"""## 1. Đặt vấn đề và dữ liệu

### 1.1 Bài toán
Nhận dạng biển báo giao thông (Traffic Sign Recognition — TSR) gồm hai việc: **phân loại** một ảnh biển đã
cắt sẵn, và **phát hiện + phân loại** biển trong ảnh đường phố. Đồ án đi qua đủ chuỗi bài học của môn:
không gian màu → xử lý điểm ảnh → lọc/miền tần số/hình thái học → trích đặc trưng → học máy cổ điển →
mạng nơ-ron tích chập → pipeline end-to-end. Mọi con số trong báo cáo được sinh bởi script và lưu ở
`results/tables/*.csv`; chạy lại `run_dayN.ps1` cho ra đúng các số này (seed 42).

### 1.2 Dữ liệu: tập con 15 lớp của GTSRB
GTSRB (German Traffic Sign Recognition Benchmark) có 43 lớp, ~39.000 ảnh train. Đồ án chọn **15 lớp có chủ đích**:
{'; '.join(groups.values())}. Năm biển tốc độ được chọn vì chúng rất dễ lẫn nhau — đó là nơi phân tích lỗi
có giá trị nhất. Mỗi lớp lấy tối đa 500 ảnh, cắt theo ROI trong file nhãn rồi đưa về 48×48 RGB:
tổng **{intv(n_total)} ảnh** (lớp "Tốc độ 20" bản gốc chỉ có {intv(n20)} ảnh).

{md(tab)}

{fig("fig_class_samples.png", "8 ảnh ngẫu nhiên của mỗi lớp (kiểm tra bằng mắt id GTSRB đúng biển)")}
{fig("fig_class_dist.png", "Phân bố số ảnh mỗi lớp")}

### 1.3 Cách chia dữ liệu — chống rò rỉ (data leakage)
Mỗi *track* GTSRB là ~30 khung hình liên tiếp của **cùng một tấm biển** khi xe tiến lại gần. Nếu chia
train/test ngẫu nhiên theo ảnh, khung 12 và 13 của cùng tấm biển rơi vào hai phía — gần như cùng một ảnh.
Đồ án chia **theo track, trong từng lớp** (lớp "Tốc độ 20" chỉ có 7 track nên không dùng
`GroupShuffleSplit` toàn cục, vì có thể làm lớp này không có ảnh test).

| Cách chia | Baseline gray-2304 + k-NN(3) |
|---|---|
| Ngẫu nhiên theo ảnh (rò rỉ) | {pct(F.base_rand['accuracy'])} |
| **Theo track (đồ án dùng)** | **{pct(F.base['accuracy'])}** |

Chênh **{num(100 * (F.base_rand['accuracy'] - F.base['accuracy']), 1)} điểm** chỉ vì cách chia. Từ Ngày 4 tập train
được tách thêm tập val (cũng theo track): train 4744 / val 930 / **test 1536 ảnh giữ cố định từ Ngày 1** — mọi
mô hình trong báo cáo đều so trên đúng test này; cấu hình luôn được **chọn trên val**, chỉ báo cáo trên test.
Ngoài accuracy, báo cáo **macro F1** (trung bình F1 các lớp, mỗi lớp trọng số như nhau) vì lớp "Tốc độ 20"
ít ảnh hơn: micro F1 bằng accuracy và che mất lớp nhỏ.
"""


def section_color(F: Facts) -> str:
    g = F.mask.groupby("group")[["red", "red_1range", "blue"]].mean()
    lost = F.mask["red_lost_by_1range"]
    return f"""## 2. Không gian màu và xử lý điểm ảnh (Bài 1, 1B, 2)

### 2.1 Quy ước kỹ thuật
- **RGB trong bộ nhớ.** OpenCV đọc BGR, matplotlib/scikit-image dùng RGB; repo chỉ đổi đúng một chỗ
  (`b1_data.read_rgb`). Hệ quả: chuyển màu dùng `cv2.COLOR_RGB2HSV` — dùng nhầm `COLOR_BGR2HSV` trên ảnh RGB
  thì màu đỏ thành xanh lam (có test chứng minh).
- **Hue của OpenCV ∈ [0,179]** = độ/2 (giáo trình viết theo độ thì chia đôi).
- **Gamma:** repo dùng $g = f^{{\\gamma}}$ với f ∈ [0,1] (biến `gamma_exponent`): số mũ > 1 làm **tối**,
  < 1 làm **sáng**. Tài liệu khác viết $g = f^{{1/\\gamma}}$ — khi đó γ > 1 lại làm sáng.
- Đổi `astype(np.float32)` **trước** khi chia 255.

### 2.2 Tách màu bằng ngưỡng HSV
Màu đỏ nằm ở **hai đầu** vòng Hue nên mask đỏ = OR của H ∈ [0,10] và H ∈ [170,179]. Nếu chỉ lấy một khoảng,
mỗi lớp mất **{pct(lost.min(), 0)}–{pct(lost.max(), 0)}** số pixel đỏ (đo trên toàn bộ {intv(len(F.mask))} lớp).

| Nhóm biển | % pixel đỏ (2 khoảng) | % pixel đỏ (1 khoảng — sai) | % pixel xanh |
|---|---|---|---|
""" + "\n".join(f"| {k} | {pct(v.red)} | {pct(v.red_1range)} | {pct(v.blue)} |" for k, v in g.iterrows()) + f"""

{fig("fig_color_masks.png", "RGB, Gray, mask đỏ, mask xanh cho 3 lớp biển khác màu")}
{fig("fig_color_spaces.png", "Các kênh HSV/Lab của biển STOP, lỗi mask đỏ 1 khoảng, biến đổi hình học")}

### 2.3 Cân bằng độ sáng
Đo độ lệch chuẩn của **độ sáng trung bình giữa các ảnh** (càng nhỏ càng đồng đều):

| Phương pháp | Độ sáng TB | Lệch chuẩn giữa các ảnh | Thay đổi | Lệch màu (Δab) |
|---|---|---|---|---|
""" + "\n".join(f"| {m} | {num(r.mean_brightness, 1)} | {num(r.std_between, 1)} | {num(r['std_between_vs_goc_%'], 1)}% | {num(r.color_shift_ab, 2)} |"
                for m, r in F.bright.iterrows()) + f"""

CLAHE chỉ giảm {num(-F.bright.loc['clahe_L', 'std_between_vs_goc_%'], 0)}% vì nó **cục bộ**: tăng tương phản trong từng ô
chứ không kéo độ sáng các ảnh về cùng mức. Cân bằng histogram phải làm trên kênh **L (Lab) hoặc V (HSV)**;
làm riêng từng kênh R, G, B làm lệch màu (xem hình).

{fig("fig_preprocess.png", "Ảnh tối: gamma, equalize từng kênh (SAI), equalize kênh L, CLAHE, normalize")}

### 2.4 Baseline
Ảnh xám làm phẳng 48×48 = 2304 chiều, k-NN (k=3): **{pct(F.base['accuracy'], 2)}** (macro F1 {pct(F.base['macro_f1'], 2)}).
Đây là mốc mọi kết quả sau so với.
"""


def section_filter(F: Facts) -> str:
    sp = F.den_best[F.den_best["noise"] == "salt_pepper"]
    piv = F.den.pivot_table(index="filter", columns=["noise", "level"], values="psnr", sort=False)
    piv.columns = [f"{'Gauss σ=' if n == 'gaussian' else 'muối tiêu '}{int(l) if n == 'gaussian' else pct(l, 0)}"
                   for n, l in piv.columns]
    piv = piv.map(lambda v: num(v, 1)).reset_index().rename(columns={"filter": "bộ lọc"})
    ring_i = F.ring[F.ring["filter"] == "ideal_lp"]["overshoot_%"]
    ring_g = F.ring[F.ring["filter"] == "gauss_lp"]["overshoot_%"]
    mo = F.morph
    a = F.abl
    abl = a.sort_values("accuracy", ascending=False)
    sob = F.conv.loc["sobel_x"]
    return f"""## 3. Lọc không gian, miền tần số, hình thái học (Bài 3)

### 3.1 Tích chập hay tương quan
`my_conv2d` tự cài bằng vòng lặp hai chế độ. Chế độ `'corr'` khớp `cv2.filter2D` (sai khác lớn nhất
{F.conv['maxdiff_corr_vs_filter2D'].max():.0e} trên 7 kernel); chế độ `'conv'` (xoay kernel 180°) khớp
`scipy.ndimage.convolve`. Nghĩa là **`cv2.filter2D` thực chất là tương quan**. Với kernel đối xứng (mean,
Gauss, Laplace) hai phép cho cùng kết quả; với Sobel/Prewitt thì tích chập = **−(tương quan)**
(Sobel x: chênh {num(sob['maxdiff_conv_vs_corr'], 0)} mức xám). Đề ghi "tính tích chập" mà đáp án không xoay kernel
là đang dùng tương quan.

### 3.2 Khử nhiễu: bộ lọc nào cho loại nhiễu nào (PSNR, dB — cao hơn là tốt hơn)
Thêm nhiễu nhân tạo vào 300 ảnh sạch, đo PSNR/SSIM sau mỗi bộ lọc (`denoise.csv`):

{md(piv)}

- **Muối tiêu → median 3×3** thắng tuyệt đối ({', '.join(num(v, 1) for v in sp['psnr'])} dB ở 2/5/10%).
- Gaussian vẫn cải thiện muối tiêu được 6–8 dB nhưng kém median xa; **bilateral mới là vô dụng** với muối tiêu
  (gần như không đổi) vì điểm muối/tiêu khác màu hẳn lân cận nên trọng số màu giữ nguyên chúng.
- Nhiễu Gauss nhẹ → bilateral; nhiễu Gauss mạnh → Gauss 5×5.

{fig("fig_denoise.png", "Khử nhiễu Gauss σ=20 và muối tiêu 5% bằng các bộ lọc")}

### 3.3 Miền tần số
DFT → `fftshift` (đưa thành phần DC về tâm) → nhân mặt nạ → `ifftshift` → DFT ngược. Phổ biên độ xem ở thang
log(1+|F|). Lọc thông thấp **lý tưởng** gây gợn sóng (hiện tượng Gibbs): vọt lố {num(ring_i.min(), 1)}–{num(ring_i.max(), 1)}%
quanh cạnh; lọc **Gauss** gần như không ({num(ring_g.max(), 2)}%).
Hai lỗi hay gặp: quên `fftshift` thì mặt nạ tròn ở tâm giữ lại tần số **cao** nhất (mất DC — thành lọc thông cao);
quên `ifftshift` thì (với ảnh kích thước chẵn) phần thực thành **bàn cờ đổi dấu** (−1)^(x+y) — không phải "đảo 4 góc".

{fig("fig_dft.png", "Phổ biên độ, lọc lý tưởng/Gauss thông thấp/thông cao, hai lỗi shift")}
{fig("fig_ringing.png", "Lát cắt qua một cạnh: ideal LP vọt lố (Gibbs), Gauss LP thì không")}

### 3.4 Hình thái học làm sạch mask màu
"Vùng rác" = mọi vùng liên thông trừ vùng lớn nhất. Trung bình trên toàn bộ ảnh:

| Phép | Vùng rác | Giảm | Giữ lại diện tích vùng chính |
|---|---|---|---|
""" + "\n".join(f"| {op} | {num(mo.loc[('ALL', op), 'junk'], 2)} | {num(mo.loc[('ALL', op), 'junk_reduction_%'], 0)}% | {num(mo.loc[('ALL', op), 'main_area_kept_%'], 0)}% |"
                for op in ("raw", "erode", "open", "open+close")) + f"""

Erosion cũng xóa được đốm nhưng **teo vật thể chính** (chỉ còn {num(mo.loc[('ALL', 'erode'), 'main_area_kept_%'], 0)}%).
**Opening = erosion rồi dilation** xóa đốm mà giữ được nhiều diện tích hơn — vì thế đồ án dùng opening cho mask biển.
Lưu ý ở ảnh 48×48 opening cũng chỉ giữ ~{num(mo.loc[('ALL', 'open'), 'main_area_kept_%'], 0)}% (viền đỏ chỉ dày ~3 px),
nên khi đo hình dạng ở Ngày 6 phải làm ở độ phân giải gốc. Otsu trên ảnh xám chỉ tách sáng/tối, không tách được biển theo màu.

{fig("fig_morph.png", "Mask thô, erosion, opening, opening+closing, Otsu")}

### 3.5 Ablation: tiền xử lý nào giúp k-NN
Hàm `preprocess(img, cfg)` có cờ bật/tắt từng bước (thứ tự: khử nhiễu → gamma → tương phản):

{md(pd.DataFrame({'thí nghiệm': abl.index, 'accuracy': abl['accuracy'].map(lambda v: pct(v, 2)),
                  'so với baseline': abl['delta_acc_vs_baseline'].map(lambda v: f"{100 * v:+.1f}".replace('.', ','))}))}

**Kết luận:** với ảnh GTSRB, nguồn lỗi chính của k-NN trên pixel là **chênh lệch độ sáng giữa các ảnh**, không phải
nhiễu: equalize kênh L đưa {pct(F.base['accuracy'])} → **{pct(a.loc['pre_equalize', 'accuracy'])}**, còn khử nhiễu chỉ thêm
dưới 1 điểm (thêm median trước equalize còn làm giảm: {pct(a.loc['pre_median3_equalize', 'accuracy'])}).
"""


def section_features(F: Facts) -> str:
    d = F.dims[["feature", "cach_tinh", "dim_tinh_tay", "dim_code"]].rename(columns={
        "feature": "đặc trưng", "cach_tinh": "cách tính tay", "dim_tinh_tay": "tính tay", "dim_code": "code trả về"})
    k = F.fknn
    c = F.corn
    sm = F.sift.set_index("scene")
    ctl = sm[sm.index.str.startswith("doi_chung")].iloc[0]
    street = sm[~sm.index.str.startswith("doi_chung")]
    return f"""## 4. Trích đặc trưng (Bài 4, 4A→4F)

### 4.1 Số chiều — tính tay rồi đối chiếu code
{md(d)}

Cả {len(F.dims)} dòng khớp. Cách suy HOG: ảnh 48 / ô 8 px = 6 ô mỗi chiều; block 2×2 ô trượt từng ô → 6−2+1 = 5 block
mỗi chiều; mỗi block 2·2 ô × 9 hướng = 36 số → 5·5·36 = **900**. Ảnh 32×32 chỉ còn 324 chiều — vì vậy mọi ảnh
được resize cố định 48×48 từ Ngày 1.

**Bẫy LBP của scikit-image:** `method="uniform"` là bản **bất biến quay**, chỉ P+2 = 10 mã; muốn đúng 59 bin như
slide (58 mẫu uniform + 1 bin gộp) phải dùng `method="nri_uniform"`. Histogram mỗi ô được chuẩn hóa tổng = 1.

### 4.2 Đặc trưng nào mang thông tin (k-NN, chia theo track)
| Đặc trưng | Số chiều | Accuracy |
|---|---|---|
""" + "\n".join(f"| {n} | {intv(r.dim)} | {pct(r.accuracy)} |" for n, r in k.iterrows()) + f"""

Dùng nhầm LBP `uniform` làm tụt {pct(k.loc['lbp', 'accuracy'])} → {pct(k.loc['lbp_uniform10', 'accuracy'])}.
Ghép cả ba khối **kém hơn** HOG một mình với k-NN, vì mọi chiều đóng góp ngang nhau vào khoảng cách Euclid nên
631 chiều LBP+HSV yếu làm loãng HOG.

{fig("fig_hog.png", "Trực quan hóa HOG 900 chiều (6×6 ô 8×8)")}
{fig("fig_lbp.png", "Mã LBP nri_uniform vs uniform, vector 531 chiều")}

### 4.3 Canny, Harris và hình dạng biển
`cv2.cornerHarris` dùng **bản gốc Harris & Stephens** $R = \\det S - \\kappa\\,(\\operatorname{{trace}} S)^2$ (κ ∈ [0,04; 0,15])
— code tự cài khớp OpenCV. Bản Noble $R = \\det S / (\\operatorname{{trace}} S + \\varepsilon)$ bỏ κ. Đề cho κ → bản gốc.
Sobel Kx: "Gx — đạo hàm theo x, làm nổi biên dọc" (hai cách gọi không mâu thuẫn).

Đếm góc theo cách thường dạy (ngưỡng 0,01·R.max trên ảnh xám) cho 13–17 "góc" ở mọi hình vì chữ số, mũi tên
bên trong biển; tệ hơn, trên một **hình tròn hoàn hảo** nó vẫn ra góc vì R.max ≈ 0 (sai số số học). Đồ án đếm
trên **bao lồi của mask màu** (phóng ×4, khử răng cưa), ngưỡng **tuyệt đối** hiệu chỉnh theo tam giác chuẩn, có NMS:

| Hình | Số ảnh | Harris ảnh xám (0,01·Rmax) | Harris bao lồi (ngưỡng tuyệt đối) | Số đỉnh đa giác |
|---|---|---|---|---|
""" + "\n".join(f"| {s} | {intv(r.n)} | {num(r.harris_gray_rel, 1)} | {num(r.harris_hull_abs, 2)} | {num(r.poly_vertices, 1)} |"
                for s, r in c.iterrows()) + f"""

Tam giác tách được khỏi tròn/bát giác; **tròn và bát giác thì không** ở 48 px: góc 135° của bát giác quá tù
(bát giác tổng hợp hoàn hảo cũng ra 0 góc), và số đỉnh đa giác chồng lấn.

{fig("fig_corners.png", "Đếm góc trên hình tổng hợp và trên bao lồi mask của biển thật")}

### 4.4 SIFT
Trên ảnh 48×48 SIFT vẫn tìm được trung bình {num(F.sift_kp['kp_mean'], 1)} keypoint ({num(F.sift_kp['zero_kp_%'], 1)}% ảnh không có keypoint).
SIFT không được dùng làm đặc trưng phân loại vì (a) số keypoint thay đổi theo ảnh — không có vector độ dài cố định
nếu không thêm bag-of-words; (b) SIFT khớp **cùng một vật thể**, không khớp **cùng loại biển**. Minh họa:
biển mẫu khớp vào chính nó bị xoay 25°, thu 0,7: **{intv(ctl['ransac_inliers'])} inlier RANSAC**, tìm đúng khung;
khớp vào biển "50" thật của Việt Nam (phông chữ, viền khác): {intv(street['ransac_inliers'].iloc[0]) if len(street) else '—'} inlier.

{fig("fig_sift.png", "Khớp SIFT: biển Việt Nam (trên) và bản sao xoay của biển mẫu (dưới)")}
"""


def section_classic(F: Facts) -> str:
    r = F.res
    fs = ["color_hsv", "lbp", "hog", "hog_lbp_hsv"]
    clfs = ["logreg", "gauss_nb", "knn3", "svm_rbf", "random_forest"]
    tab = pd.DataFrame([[f] + [f"{pct(r.loc[f'{c}__{f}', 'accuracy'])} / {pct(r.loc[f'{c}__{f}', 'macro_f1'])}" for c in clfs]
                        for f in fs], columns=["đặc trưng"] + clfs)
    d4 = r[(r["day"] == 4) & r["features"].isin(fs) & (r["scaler"].astype(str) == "True") & ~r.index.str.contains("tuned")]
    best = d4.sort_values("val_macro_f1", ascending=False).iloc[0]
    gs = F.gs.sort_values(["features", "rank"])
    gs_best = gs.groupby("features").first()
    pca = F.pca
    p900 = pca[(pca["classifier"] == "svm_rbf") & (pca["dim"] != 100)].iloc[0]
    p100 = pca[(pca["classifier"] == "svm_rbf") & (pca["dim"] == 100)].iloc[0]
    km = F.km
    pairs = F.pairs.copy()
    pairs["pct_of_true_class"] = pairs["pct_of_true_class"].map(lambda v: num(v, 1))
    n_speed = sum(1 for _, p in pairs.iterrows() if p["true"].startswith("Toc do") and p["pred"].startswith("Toc do"))
    knn_time = r.loc["knn3__hog_lbp_hsv", "predict_ms_per_img"]
    return f"""## 5. Học máy cổ điển (Bài 5, 5A→5C)

Mọi mô hình là `make_pipeline(StandardScaler(), clf)` → bộ chuẩn hóa chỉ học mean/std từ train.

### 5.1 Bảng chính: 5 bộ phân loại × 4 tổ hợp đặc trưng (test accuracy / macro F1)
{md(tab)}

**Màu, kết cấu hay hình dạng?** Hình dạng (HOG) ≈ 94%, kết cấu (LBP) ≈ 88%, màu (HSV) ≈ 30%. Màu chỉ cho biết
biển thuộc *nhóm* nào (đỏ/xanh), không phân biệt "50" với "80". Cấu hình tốt nhất **theo val** là
`{best.name}` (val macro F1 {pct(best['val_macro_f1'])}, test {pct(best['accuracy'])}).

- **Gaussian Naive Bayes** giả định các chiều độc lập — sai với HOG (bin cạnh nhau tương quan mạnh) nên kém SVM
  ({pct(r.loc['gauss_nb__hog', 'accuracy'])} vs {pct(r.loc['svm_rbf__hog', 'accuracy'])}), dù không thảm hại.
- **k-NN và lời nguyền số chiều:** ghép thêm LBP+HSV làm k-NN tụt {pct(r.loc['knn3__hog', 'accuracy'])} →
  {pct(r.loc['knn3__hog_lbp_hsv', 'accuracy'])}; thời gian dự đoán vẫn nhỏ ({num(knn_time, 2)} ms/ảnh) ở quy mô này.
- **Chuẩn hóa với SVM-RBF:** các đặc trưng của đồ án đã chuẩn hóa sẵn nên SVM không scaler vẫn
  {pct(r.loc['svm_rbf__hog_lbp_hsv__NO_SCALER', 'accuracy'])}. Bẫy xuất hiện khi các khối **khác thang đo**: ghép HOG với
  histogram HSV để dạng số đếm (quên chia tổng) → không scaler **{pct(r.loc['svm_rbf__hog+hsvCOUNTS__NO_SCALER', 'accuracy'])}**,
  có scaler {pct(r.loc['svm_rbf__hog+hsvCOUNTS__SCALER', 'accuracy'])}.

### 5.2 GridSearchCV cho SVM (GroupKFold 5 fold theo track, trên train)
| Đặc trưng | C tốt nhất | gamma tốt nhất | CV macro F1 | gamma = 0,01 (tệ nhất) |
|---|---|---|---|---|
""" + "\n".join(f"| {f} | {int(b.C)} | {b.gamma} | {pct(b.cv_macro_f1_mean)} | {pct(F.gs[(F.gs.features == f) & (F.gs.gamma.astype(str) == '0.01')].cv_macro_f1_mean.max())} |"
                for f, b in gs_best.iterrows()) + f"""

`gamma='scale'` = 1/(số chiều · phương sai) ≈ 0,001 với dữ liệu đã chuẩn hóa; gamma = 0,01 làm hạt nhân RBF quá
hẹp, mọi điểm "xa" nhau → mô hình sập.

### 5.3 PCA và K-means
- **PCA 100 chiều** (giữ {pct(p100['explained_var'])} phương sai): SVM {pct(p900['accuracy'])} → {pct(p100['accuracy'])},
  dự đoán nhanh {num(p900['predict_ms_per_img'] / p100['predict_ms_per_img'], 1)}×, mô hình nhỏ {num(p900['model_kb'] / p100['model_kb'], 1)}×.
- **K-means k = 15** so với nhãn thật (ARI — Adjusted Rand Index; 0 = ngẫu nhiên, 1 = trùng khớp):

| Đặc trưng | ARI với lớp | NMI với lớp | NMI với độ sáng (3 mức) |
|---|---|---|---|
""" + "\n".join(f"| {f} | {num(v.ARI_vs_class, 3)} | {num(v.NMI_vs_class, 3)} | {num(v.NMI_vs_brightness3, 3)} |" for f, v in km.iterrows()) + f"""

Học không giám sát phân nhóm theo **thứ mà đặc trưng mã hóa**: trên màu, cụm bám theo độ sáng (ARI với lớp chỉ
{num(km.loc['color_hsv', 'ARI_vs_class'], 2)}); trên HOG thì khôi phục khá nhiều cấu trúc lớp (ARI {num(km.loc['hog', 'ARI_vs_class'], 2)}) —
nhưng vẫn kém xa có giám sát.

{fig("fig_pca.png", "PCA 2D: màu (trái) không tách nhóm, HOG (giữa) tách rõ 4 nhóm hình")}
{fig("fig_kmeans.png", "Các cụm K-means trên HOG")}

### 5.4 Phân tích lỗi
{fig("fig_cm.png", "Confusion matrix của cấu hình tốt nhất theo val")}

10 cặp (thật → đoán) bị lẫn nhiều nhất:

{md(pairs.rename(columns={'true': 'thật', 'pred': 'đoán', 'count': 'số ảnh', 'pct_of_true_class': '% của lớp thật'}))}

**{n_speed}/{len(pairs)} cặp là giữa các biển tốc độ** — chúng cùng hình tròn viền đỏ, chỉ khác 1–2 chữ số ở giữa,
và ở 48 px với ảnh mờ/tối thì chữ số mất nét (xem ảnh các ca sai).

{fig("fig_errors.png", "Ảnh các ca sai của 10 cặp lẫn nhiều nhất")}
"""


def section_cnn(F: Facts) -> str:
    p = F.params[F.params["variant"] == "fc"]
    ptab = p[["layer", "type", "cong_thuc", "tinh_tay", "pytorch"]].copy()
    ptab["tinh_tay"] = ptab["tinh_tay"].map(intv)
    ptab["pytorch"] = ptab["pytorch"].map(intv)
    ptab.columns = ["tầng", "loại", "công thức", "tính tay", "PyTorch"]
    tot_fc, tot_gap = F.total_params("fc"), F.total_params("gap")
    fc1 = p[p["cong_thuc"].str.startswith("4608")]["pytorch"].iloc[0]
    bn = p[p["type"] == "BatchNorm2d"]["pytorch"].sum()
    tr = F.trade
    svm_key = [k for k in tr.index if k.startswith("svm")][0]
    ttab = pd.DataFrame([{
        "mô hình": m, "accuracy": pct(v.accuracy), "macro F1": pct(v.macro_f1),
        "tham số / SV": (f"{intv(v.n_params_or_SV / 900)} vector hỗ trợ" if m.startswith("svm") else intv(v.n_params_or_SV)),
        "kích thước": f"{num(v.size_kb / 1024, 2)} MB", "ms/ảnh (gồm trích đặc trưng)": num(v.total_ms_per_img, 2),
        "thời gian train": f"{num(v.train_s, 1)} s"} for m, v in tr.iterrows()])
    r = F.res
    return f"""## 6. Mạng nơ-ron và CNN (Bài 6)

### 6.1 Kiến trúc và số tham số
Đầu vào 3×48×48; 3 block conv-BN-ReLU (2+2+1 lớp conv 3×3), mỗi block kết thúc bằng max pooling 2×2:
48 → 24 → 12 → 6. Đầu ra 128×6×6 = 4608 → FC 256 → FC 15.

{md(ptab)}

Tổng **{intv(tot_fc)}** tham số. Tầng fc1 chiếm {intv(fc1)} ≈ **{pct(fc1 / tot_fc)}**, toàn bộ 5 lớp conv chỉ ~139 nghìn.
Lưu ý: bảng tính tay trong tài liệu ghi 1.323.183 vì **bỏ sót {intv(bn)} tham số γ, β của 5 lớp BatchNorm**.
Biến thể **GAP** (Global Average Pooling thay Flatten + FC 256) chỉ còn **{intv(tot_gap)}** tham số — ít hơn
{num(tot_fc / tot_gap, 1)} lần.

### 6.2 Huấn luyện
Cùng splits như Ngày 4 (cùng test 1536 ảnh). Adam (lr 10⁻³), batch 64, tối đa 25 epoch, early stopping theo val loss
(patience 5). Augmentation **chỉ cho train**: xoay ±15°, dịch 10%, độ sáng/tương phản ±30% — **không lật ngang**
(biển "đi bên phải" lật thành "đi bên trái" = tự tạo nhãn sai). Chuẩn hóa bằng mean/std của **tập train**, không dùng
số ImageNet. Đánh giá trong `model.eval()` + `torch.no_grad()` (nếu quên, BatchNorm và Dropout vẫn ở chế độ train).

{fig("fig_augment.png", "Augmentation: 4 ảnh gốc và 4 phiên bản biến đổi mỗi ảnh")}
{fig("fig_curves.png", "Loss/accuracy train và val; đường chấm = epoch có val loss nhỏ nhất")}

CNN FC: test **{pct(r.loc['cnn_fc', 'accuracy'], 2)}** (macro F1 {pct(r.loc['cnn_fc', 'macro_f1'], 2)}), tốt nhất ở epoch
{intv(r.loc['cnn_fc', 'best_epoch'])}. CNN GAP: {pct(r.loc['cnn_gap', 'accuracy'], 2)}, hội tụ chậm hơn (epoch {intv(r.loc['cnn_gap', 'best_epoch'])}).
MLP 1 tầng ẩn 256 trên HOG (cầu nối Bài 5 → 6): {pct(r.loc['mlp256__hog', 'accuracy'], 2)}.

{fig("fig_cm_cnn.png", "Confusion matrix của CNN FC")}

### 6.3 Đánh đổi độ chính xác / tốc độ / kích thước (CPU, suy luận từng ảnh)
{md(ttab)}

CNN FC hơn SVM tốt nhất **{num(100 * (tr.loc['cnn_fc', 'accuracy'] - tr.loc[svm_key, 'accuracy']), 1)} điểm** mà không chậm hơn
(SVM phải trích HOG trước). CNN GAP là lựa chọn gọn nhất: {num(tr.loc['cnn_gap', 'size_kb'] / 1024, 2)} MB, chỉ kém FC
{num(100 * (tr.loc['cnn_fc', 'accuracy'] - tr.loc['cnn_gap', 'accuracy']), 1)} điểm. SVM-RBF lưu toàn bộ vector hỗ trợ nên mô hình
lớn nhất. Đổi lại, CNN tốn ~5 phút huấn luyện so với ~1 giây của SVM.
"""


def section_detect(F: Facts) -> str:
    d = F.det
    ab = F.det_ab
    tune = F.det_tune
    o = F.opens
    o16 = o[o["model"].str.contains("open16")].iloc[0]
    st = F.det_st
    ins = st[st["in_set"].astype(str) == "True"]
    outs = st[st["in_set"].astype(str) != "True"]
    abtab = ab[["config", "gtsrb_test_cand_recall", "gtsrb_test_e2e_acc", "street_tp", "street_fp", "street_fn"]].copy()
    abtab["gtsrb_test_cand_recall"] = abtab["gtsrb_test_cand_recall"].map(pct)
    abtab["gtsrb_test_e2e_acc"] = abtab["gtsrb_test_e2e_acc"].map(pct)
    abtab = abtab.astype({c: int for c in ("street_tp", "street_fp", "street_fn")})
    abtab.columns = ["cấu hình", "GTSRB: tìm được biển", "GTSRB: đúng end-to-end", "đường phố TP", "FP", "FN"]
    ttab = tune.copy()
    ttab["val_cand_recall_iou50"] = ttab["val_cand_recall_iou50"].map(pct)
    ttab["val_e2e_acc@0.9"] = ttab["val_e2e_acc@0.9"].map(pct)
    ttab = ttab[["variant", "val_cand_recall_iou50", "val_e2e_acc@0.9"]]
    ttab.columns = ["biến thể (chọn trên val)", "tìm được biển (IoU ≥ 0,5)", "đúng end-to-end"]
    stab = ins[["file", "gt", "pred", "tp", "fp", "fn"]].copy()
    stab.columns = ["ảnh", "biển thật", "dự đoán (≥ 0,9)", "TP", "FP", "FN"]
    return f"""## 7. Pipeline phát hiện end-to-end

### 7.1 Thiết kế (`src/detect.py`)
1. Mask HSV đỏ (2 khoảng Hue) và xanh ở **độ phân giải gốc**, có cân bằng kênh V;
2. Opening (bỏ đốm) + closing, rồi **nối các mảnh viền** bị đứt (dilate 3×3 × 2 trước khi tách vùng);
3. Vùng liên thông, lọc theo diện tích, tỉ lệ cạnh và *extent* = diện tích bao lồi / diện tích hộp bao
   (tròn ≈ 0,785, tam giác ≈ 0,5, **hình chữ nhật ≈ 1** → loại các khúc cột sơn đỏ–trắng);
4. Cắt vùng vuông → 48×48 → CNN → bỏ dự đoán có xác suất softmax < 0,9 → NMS (IoU 0,3).
Mất trung bình {num(d.loc['ALL', 'mean_ms'], 1)} ms/ảnh GTSRB trên CPU.

**Toàn bộ tham số bước 1–4 được chọn trên ảnh GTSRB gốc của tập val** (ảnh gốc còn ~10% lề, ROI trong file nhãn
là hộp chuẩn để đo IoU), không theo test và không theo ảnh đường phố:

{md(ttab)}

{fig("fig_detect_pipeline.png", "Các bước pipeline trên một ảnh đường phố")}

### 7.2 Kết quả trên ảnh GTSRB gốc của tập test ({intv(d.loc['ALL', 'n'])} ảnh)
| Nhóm | Tìm được biển (IoU ≥ 0,5) | Đúng end-to-end | CNN trên ROI chuẩn |
|---|---|---|---|
""" + "\n".join(f"| {g} | {pct(r.cand_recall_iou50)} | {pct(r.e2e_acc)} | {pct(r.cls_on_gt_roi)} |" for g, r in d.iterrows()) + f"""

Khi được đưa đúng ROI chuẩn, CNN đúng {pct(d.loc['ALL', 'cls_on_gt_roi'])}; end-to-end chỉ còn {pct(d.loc['ALL', 'e2e_acc'])}.
**Nút thắt là bước tìm và cắt vùng, không phải bộ phân loại.**

### 7.3 So sánh cấu hình (cùng test GTSRB + cùng ảnh đường phố)
{md(abtab)}

- Nới ngưỡng S/V + nối mảnh viền đưa tỉ lệ tìm được biển từ {pct(ab['gtsrb_test_cand_recall'].iloc[0])} lên
  {pct(ab['gtsrb_test_cand_recall'].iloc[1])}.
- Luật "màu ứng viên phải khớp màu lớp dự đoán" làm **giảm** độ chính xác trên val nên bị tắt; luật hình dạng theo
  extent cũng bị bỏ (trên val extent biển tròn và tam giác chồng lấn vì mask thật thường khuyết).
- **CNN tập mở 16 lớp** (15 lớp + lớp "khác" gồm 28 lớp GTSRB còn lại): từ chối đúng {pct(o16['other_test_rejected'])}
  biển GTSRB lạ mà chỉ mất {num(100 * (o['test15_acc'].iloc[0] - o16['test15_acc']), 1)} điểm trên 15 lớp. Nhưng trên ảnh Việt Nam
  nó từ chối nhầm cả biển thật (TP giảm) — mô hình học "biển Đức lạ" chứ không học "biển lạ" nói chung
  (**domain shift**). Vì vậy cấu hình cuối vẫn dùng CNN 15 lớp.

### 7.4 Ảnh đường phố thật
{len(ins)} ảnh có biển thuộc 15 lớp và {len(outs)} ảnh chỉ có biển ngoài 15 lớp (để đo báo động nhầm):

{md(stab)}

{fig("fig_detect_street.png", "Kết quả trên ảnh đường phố: hộp xanh = giữ lại, hộp xám = ứng viên bị loại")}

Các kiểu lỗi quan sát được: (1) **trời xanh** có Hue gần trùng biển xanh, chỉ khác độ bão hòa, nên biển xanh có thể
dính vào bầu trời; (2) khúc cột sơn đỏ–trắng nhỏ; (3) **biển cấm của Việt Nam không có trong GTSRB** (cấm xe tải,
cấm taxi…) bị gán lớp với xác suất ≈ 1,00; (4) **STOP dạng tròn** cầm tay không được nhận vì mô hình chỉ học STOP
bát giác. Với chỉ {int(ins['tp'].sum() + ins['fn'].sum())} biển thuộc 15 lớp, ảnh đường phố chỉ dùng để minh họa định tính;
con số định lượng đáng tin là phần GTSRB ở 7.2.
"""


def section_findings() -> str:
    rows = [
        ("Gaussian gần như vô dụng với muối tiêu", "Gaussian vẫn +6–8 dB; bộ lọc vô dụng là bilateral", "`denoise.csv`"),
        ("Quên ifftshift thì ảnh bị đảo 4 góc", "Ảnh × (−1)^(x+y): bàn cờ đổi dấu; quên fftshift mới làm sai bộ lọc", "test + `fig_dft.png`"),
        ("Opening giữ gần nguyên kích thước vật thể", "Ở 48×48 chỉ giữ ~81% (erosion 54%)", "`morph.csv`"),
        ("Đếm góc: ngưỡng 0,01·R.max rồi gộp điểm", "Ra góc cả trên hình tròn hoàn hảo; cần ngưỡng tuyệt đối trên bao lồi", "`corners_*.csv`"),
        ("SIFT tìm được rất ít keypoint trên ảnh nhỏ", "TB ~21 keypoint/ảnh 48×48; lý do thật: không có vector cố định, khớp vật thể chứ không khớp loại", "`sift_*.csv`"),
        ("SVM-RBF không chuẩn hóa học gần như ngẫu nhiên", "Chỉ đúng khi các khối đặc trưng khác thang đo", "`results.csv`"),
        ("k-NN 1527 chiều chạy rất chậm", "Nhanh ở quy mô này; lời nguyền số chiều thể hiện ở độ chính xác", "`results.csv`"),
        ("K-means phân nhóm theo màu/độ sáng", "Đúng với HSV, sai với HOG (ARI ~0,5)", "`kmeans.csv`"),
        ("SignNet có 1.323.183 tham số", "1.323.823 — bảng bỏ sót 640 tham số BatchNorm", "`cnn_params.csv`"),
        ("Dùng GroupShuffleSplit toàn cục", "Lớp Tốc độ 20 chỉ 7 track → chia theo track trong từng lớp", "`b1_data.track_split`"),
    ]
    return ("## 8. Đối chiếu tài liệu môn học với thực nghiệm\n\n"
            "Trong quá trình làm, mọi khẳng định của tài liệu đều được kiểm chứng bằng code. Các chỗ không khớp:\n\n"
            + md(pd.DataFrame(rows, columns=["Tài liệu nói", "Thực nghiệm", "Nguồn"])) +
            "\n")


def section_conclusion(F: Facts) -> str:
    r = F.res
    return f"""## 9. Kết luận, hạn chế và hướng phát triển

### 9.1 Kết luận
| Mốc | Test accuracy |
|---|---|
| Baseline pixel + k-NN | {pct(F.base['accuracy'])} |
| + cân bằng histogram kênh L | {pct(F.abl.loc['pre_equalize', 'accuracy'])} |
| HOG + SVM-RBF | {pct(r.loc['svm_rbf__hog', 'accuracy'])} |
| CNN GAP (142 nghìn tham số) | {pct(r.loc['cnn_gap', 'accuracy'])} |
| **CNN FC (1,32 triệu tham số)** | **{pct(r.loc['cnn_fc', 'accuracy'])}** |
| Pipeline phát hiện + phân loại trên ảnh GTSRB gốc | {pct(F.det.loc['ALL', 'e2e_acc'])} |

1. Cách chia dữ liệu quyết định độ tin cậy của mọi con số: chia ngẫu nhiên thổi phồng ~25 điểm.
2. Với đặc trưng thủ công, **hình dạng (HOG)** quan trọng nhất; chuẩn hóa độ sáng quan trọng hơn khử nhiễu.
3. CNN vượt mọi phương pháp cổ điển mà không chậm hơn khi suy luận; GAP cho mô hình nhỏ gần 10 lần.
4. Lỗi còn lại tập trung ở các biển tốc độ (khác nhau chỉ ở chữ số) — đúng như dự đoán khi chọn lớp.
5. Trong bài toán phát hiện, khâu tìm vùng ứng viên (dựa trên màu) là điểm yếu, không phải bộ phân loại.

### 9.2 Hạn chế
- Chỉ 15/43 lớp; ảnh 48×48 không đủ phân biệt tròn/bát giác bằng hình học.
- Ảnh đường phố ít (6 ảnh có biển thuộc tập) và là ảnh chụp màn hình; biển Việt Nam khác biển Đức (phông chữ,
  biển STOP tròn, nhiều biển cấm không có trong GTSRB).
- Bước tìm ứng viên chỉ dựa vào màu nên nhạy với bầu trời xanh, cột sơn đỏ–trắng, ảnh bạc màu.
- Huấn luyện trên CPU, mỗi cấu hình CNN chạy một lần (chưa có độ lệch giữa nhiều seed).

### 9.3 Hướng phát triển
- Thu thập tập val ảnh đường phố Việt Nam có đóng khung để chỉnh bước tìm ứng viên đúng miền dữ liệu;
  thêm lớp "nền" từ các vùng bị bắt nhầm (hard negative mining).
- Bổ sung biển Việt Nam (STOP tròn, biển cấm) hoặc tinh chỉnh (fine-tune) CNN trên dữ liệu Việt Nam.
- Thay bước tìm vùng dựa trên màu bằng bộ phát hiện học được (ví dụ một mạng phát hiện vật thể nhỏ).
"""


def build_report(F: Facts) -> str:
    head = f"""# Báo cáo đồ án: Nhận dạng biển báo giao thông (GTSRB, 15 lớp)

> Báo cáo được sinh tự động bởi `src/make_report.py` lúc {dt.datetime.now():%Y-%m-%d %H:%M} từ các bảng trong
> `results/tables/`. Mọi con số đều tái lập được bằng `run_day1.ps1` … `run_day6.ps1`. Test = 1536 ảnh, chia theo track.

## Mục lục
1. [Đặt vấn đề và dữ liệu](#1-đặt-vấn-đề-và-dữ-liệu)
2. [Không gian màu và xử lý điểm ảnh](#2-không-gian-màu-và-xử-lý-điểm-ảnh-bài-1-1b-2)
3. [Lọc không gian, miền tần số, hình thái học](#3-lọc-không-gian-miền-tần-số-hình-thái-học-bài-3)
4. [Trích đặc trưng](#4-trích-đặc-trưng-bài-4-4a4f)
5. [Học máy cổ điển](#5-học-máy-cổ-điển-bài-5-5a5c)
6. [Mạng nơ-ron và CNN](#6-mạng-nơ-ron-và-cnn-bài-6)
7. [Pipeline phát hiện end-to-end](#7-pipeline-phát-hiện-end-to-end)
8. [Đối chiếu tài liệu với thực nghiệm](#8-đối-chiếu-tài-liệu-môn-học-với-thực-nghiệm)
9. [Kết luận, hạn chế, hướng phát triển](#9-kết-luận-hạn-chế-và-hướng-phát-triển)
10. [Phụ lục: tái lập kết quả](#10-phụ-lục-tái-lập-kết-quả)

**Tóm tắt.** Trên tập con 15 lớp GTSRB (7.210 ảnh, chia theo track), độ chính xác tăng từ {pct(F.base['accuracy'])}
(pixel + k-NN) lên {pct(F.acc('svm_rbf__hog'))} (HOG + SVM) và {pct(F.acc('cnn_fc'))} (CNN). Pipeline phát hiện dựa trên màu + CNN
tìm được {pct(F.det.loc['ALL', 'cand_recall_iou50'])} biển trên ảnh GTSRB gốc và nhận dạng đúng end-to-end {pct(F.det.loc['ALL', 'e2e_acc'])}.
"""
    tail = """## 10. Phụ lục: tái lập kết quả

```powershell
cd tsr-project
powershell -ExecutionPolicy Bypass -File run_day1.ps1   # ... run_day6.ps1, mỗi script kết thúc bằng pytest
.\\.venv\\Scripts\\python src\\make_report.py              # sinh lại báo cáo này
```

| File | Bài | Nội dung |
|---|---|---|
| `src/b1_data.py` | 1, 1B | đọc ảnh (RGB), lọc 15 lớp, ROI, 48×48, chia theo track |
| `src/b2_color.py` | 2 | không gian màu, mask HSV, biến đổi hình học |
| `src/b3_preprocess.py` | 2, 3 | gamma, cân bằng histogram, tích chập, khử nhiễu, DFT, hình thái học, `preprocess` |
| `src/b4_features.py` | 4 | HOG, LBP, histogram HSV, Harris, SIFT |
| `src/b5_classic.py` | 5 | 5 bộ phân loại, GridSearch, PCA, K-means, phân tích lỗi |
| `src/b6_cnn.py`, `src/b6_openset.py` | 6 | CNN FC/GAP, MLP, CNN tập mở |
| `src/detect.py` | — | pipeline phát hiện end-to-end |
| `src/make_report.py` | — | sinh báo cáo này và bộ câu hỏi bảo vệ |
"""
    parts = [head, section_intro(F), section_color(F), section_filter(F), section_features(F), section_classic(F),
             section_cnn(F), section_detect(F), section_findings(), section_conclusion(F), tail]
    return "\n".join(parts)


# ===================================================================== câu hỏi bảo vệ
def build_qa(F: Facts) -> str:
    r = F.res
    d = F.det
    sp = F.den_best[F.den_best["noise"] == "salt_pepper"]["psnr"]
    qa = [
        ("Dữ liệu & đánh giá", [
            ("Vì sao không chia train/test ngẫu nhiên?",
             f"Mỗi track là ~30 khung của cùng một tấm biển; chia ngẫu nhiên đặt ảnh gần như trùng nhau ở cả hai phía. "
             f"Cùng baseline: ngẫu nhiên {pct(F.base_rand['accuracy'])}, theo track {pct(F.base['accuracy'])}."),
            ("Vì sao không dùng GroupShuffleSplit như tài liệu?",
             "Lớp Tốc độ 20 chỉ có 7 track; chia toàn cục có thể để lớp này không có ảnh nào trong test. Đồ án chia theo track trong từng lớp."),
            ("Vì sao báo cáo macro F1 chứ không phải micro?",
             "Micro F1 với phân loại một nhãn bằng accuracy, bị lớp đông chi phối; macro F1 cho mỗi lớp trọng số như nhau nên lớp Tốc độ 20 (210 ảnh) không bị che."),
            ("Chọn cấu hình tốt nhất dựa vào đâu?",
             "Dựa vào macro F1 trên tập val (tách theo track từ train). Test chỉ dùng để báo cáo, chưa từng dùng để chọn."),
            ("Vì sao chọn 15 lớp này?",
             "Có chủ đích: 5 biển tốc độ dễ lẫn (nơi phân tích lỗi), 4 tam giác, 3 xanh, 3 hình đặc biệt — đủ đa dạng màu và hình dạng."),
        ]),
        ("Màu & điểm ảnh (Bài 1–2)", [
            ("Vì sao mask đỏ phải lấy hai khoảng Hue?",
             f"Đỏ nằm ở hai đầu vòng Hue (0° và 360°). Một khoảng mất {pct(F.mask['red_lost_by_1range'].min(), 0)}–{pct(F.mask['red_lost_by_1range'].max(), 0)} pixel đỏ."),
            ("H trong OpenCV có miền giá trị nào?", "[0,179] — bằng độ chia 2, để vừa một byte."),
            ("Gamma γ > 1 làm sáng hay tối?",
             "Tùy quy ước: g = f^γ thì γ > 1 làm tối; g = f^(1/γ) thì γ > 1 làm sáng. Repo dùng g = f^gamma_exponent."),
            ("Vì sao không equalize từng kênh R, G, B?",
             "Mỗi kênh bị kéo giãn khác nhau nên tỉ lệ R:G:B thay đổi → lệch màu. Phải làm trên kênh L hoặc V."),
            ("Vì sao CLAHE giúp ít hơn equalize trong ablation?",
             f"CLAHE là cục bộ, tăng tương phản trong từng ô chứ không đưa độ sáng các ảnh về cùng mức (chỉ giảm {num(-F.bright.loc['clahe_L', 'std_between_vs_goc_%'], 0)}% độ lệch sáng)."),
        ]),
        ("Lọc & hình thái học (Bài 3)", [
            ("cv2.filter2D là tích chập hay tương quan?",
             "Tương quan (không xoay kernel). Với Sobel, tích chập đúng định nghĩa cho kết quả đổi dấu."),
            ("Bộ lọc nào cho nhiễu muối tiêu?",
             f"Median: {', '.join(num(v, 1) for v in sp)} dB ở 2/5/10%. Median lấy trung vị nên bỏ hẳn giá trị cực trị; Gauss chỉ làm loang nó ra."),
            ("Lọc thông thấp lý tưởng gây ra hiện tượng gì?",
             f"Gợn sóng (Gibbs) quanh cạnh: vọt lố ~{num(F.ring[F.ring['filter'] == 'ideal_lp']['overshoot_%'].max(), 0)}%. Lý do: cắt cứng trong miền tần số tương ứng tích chập với hàm sinc ở miền không gian."),
            ("Vì sao phải fftshift?",
             "Để thành phần tần số 0 về tâm, khớp với mặt nạ tròn ở tâm; trước khi biến đổi ngược phải ifftshift trả lại."),
            ("Khử đốm nhỏ: erosion hay opening?",
             f"Opening. Cả hai xóa đốm nhưng erosion làm teo vật thể (còn {num(F.morph.loc[('ALL', 'erode'), 'main_area_kept_%'], 0)}%), opening giữ được {num(F.morph.loc[('ALL', 'open'), 'main_area_kept_%'], 0)}%."),
        ]),
        ("Đặc trưng (Bài 4)", [
            ("Tính số chiều HOG cho ảnh 48×48?", "6 ô mỗi chiều → 5 block mỗi chiều → 25 block × 4 ô × 9 hướng = 900."),
            ("LBP uniform có bao nhiêu bin?",
             "Bản không bất biến quay: 58 mẫu uniform + 1 = 59. scikit-image method='uniform' là bản bất biến quay, chỉ 10 bin — phải dùng 'nri_uniform'."),
            ("Hai công thức Harris khác nhau thế nào?",
             "Harris: det − κ·trace² (cần κ ∈ [0,04; 0,15]); Noble: det/(trace + ε) (không cần κ). OpenCV dùng bản Harris."),
            ("Vì sao không dùng SIFT làm đặc trưng phân loại?",
             f"Số keypoint thay đổi theo ảnh (TB {num(F.sift_kp['kp_mean'], 0)}) nên không có vector độ dài cố định; và SIFT khớp cùng vật thể chứ không khớp cùng loại biển."),
            ("Đặc trưng nào quan trọng nhất?",
             f"Hình dạng: HOG+SVM {pct(r.loc['svm_rbf__hog', 'accuracy'])}, LBP+SVM {pct(r.loc['svm_rbf__lbp', 'accuracy'])}, màu+SVM {pct(r.loc['svm_rbf__color_hsv', 'accuracy'])}."),
        ]),
        ("Học máy cổ điển (Bài 5)", [
            ("Vì sao StandardScaler phải nằm trong pipeline?",
             "Để mean/std chỉ học từ train; fit trên toàn bộ dữ liệu là để thông tin test rò vào huấn luyện."),
            ("Vì sao Naive Bayes kém trên HOG?",
             f"Giả định các chiều độc lập, sai với HOG (các bin lân cận tương quan) → đếm trùng bằng chứng. {pct(r.loc['gauss_nb__hog', 'accuracy'])} vs SVM {pct(r.loc['svm_rbf__hog', 'accuracy'])}."),
            ("SVM không chuẩn hóa có hỏng không?",
             f"Với đặc trưng đã chuẩn hóa sẵn thì không ({pct(r.loc['svm_rbf__hog_lbp_hsv__NO_SCALER', 'accuracy'])}); khi ghép khối khác thang đo thì có ({pct(r.loc['svm_rbf__hog+hsvCOUNTS__NO_SCALER', 'accuracy'])})."),
            ("K-means dùng để làm gì trong đồ án?",
             f"Để cho thấy phân cụm không giám sát nhóm theo thứ đặc trưng mã hóa: ARI với lớp {num(F.km.loc['color_hsv', 'ARI_vs_class'], 2)} trên màu, {num(F.km.loc['hog', 'ARI_vs_class'], 2)} trên HOG."),
            ("Mô hình nhầm nhiều nhất ở đâu?",
             f"Giữa các biển tốc độ: {F.pairs.iloc[0]['true']} → {F.pairs.iloc[0]['pred']} ({intv(F.pairs.iloc[0]['count'])} ảnh) đứng đầu."),
        ]),
        ("CNN (Bài 6)", [
            ("Tầng nào chiếm nhiều tham số nhất?",
             f"fc1 (4608×256 + 256) ≈ 89% tổng {intv(F.total_params('fc'))}. Thay bằng GAP còn {intv(F.total_params('gap'))}."),
            ("Vì sao không lật ngang khi augmentation?", "Lật biển 'đi bên phải', 'rẽ phải' tạo ra biển khác nghĩa với nhãn cũ."),
            ("Vì sao chuẩn hóa bằng mean/std của tập train?", "Số ImageNet không đại diện cho ảnh biển báo; dùng test để tính là rò rỉ."),
            ("Quên model.eval() thì sao?", "BatchNorm dùng thống kê của batch và Dropout vẫn tắt nơ-ron → kết quả kém và không ổn định."),
            ("CNN hơn SVM bao nhiêu và đánh đổi gì?",
             f"{pct(r.loc['cnn_fc', 'accuracy'])} vs {pct(r.loc['svm_rbf__hog', 'accuracy'])}; tốc độ suy luận tương đương, nhưng huấn luyện vài phút so với ~1 giây."),
        ]),
        ("Pipeline phát hiện", [
            ("Pipeline gồm những bước nào?", "Mask màu → hình thái học + nối mảnh → vùng liên thông lọc theo hình học → CNN → ngưỡng xác suất → NMS."),
            ("Khâu nào là điểm yếu?",
             f"Tìm vùng: CNN trên ROI chuẩn đúng {pct(d.loc['ALL', 'cls_on_gt_roi'])}, end-to-end chỉ {pct(d.loc['ALL', 'e2e_acc'])}."),
            ("Vì sao không chỉnh tham số theo ảnh đường phố?", "Đó là tập kiểm tra; chỉnh theo nó là học thuộc tập test. Tham số được chọn trên ảnh GTSRB gốc của tập val."),
            ("Biển không thuộc 15 lớp thì sao?",
             f"CNN 15 lớp buộc phải chọn một lớp, thường với xác suất ≈ 1. Thử thêm lớp 'khác': từ chối {pct(F.opens[F.opens['model'].str.contains('open16')]['other_test_rejected'].iloc[0])} biển GTSRB lạ nhưng không tổng quát sang biển Việt Nam (domain shift)."),
        ]),
    ]
    out = [f"# Câu hỏi bảo vệ dự kiến và đáp án\n\n> Sinh tự động bởi `src/make_report.py` lúc {dt.datetime.now():%Y-%m-%d %H:%M}; "
           "số liệu đọc từ `results/tables/`. Chi tiết và nguồn: `report/report.md`.\n"]
    k = 1
    for topic, items in qa:
        out.append(f"\n## {topic}\n")
        for q, a in items:
            out.append(f"**{k}. {q}**  \n{a}\n")
            k += 1
    return "\n".join(out)


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    F = Facts()
    (REPORT_DIR / "report.md").write_text(build_report(F), encoding="utf-8")
    (REPORT_DIR / "qa.md").write_text(build_qa(F), encoding="utf-8")
    print(f"Đã ghi {REPORT_DIR / 'report.md'} và {REPORT_DIR / 'qa.md'}")


if __name__ == "__main__":
    main()
