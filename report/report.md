# Báo cáo đồ án: Nhận dạng biển báo giao thông (GTSRB, 15 lớp)

> Báo cáo được sinh tự động bởi `src/make_report.py` lúc 2026-12-22 20:53 từ các bảng trong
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

**Tóm tắt.** Trên tập con 15 lớp GTSRB (7.210 ảnh, chia theo track), độ chính xác tăng từ 57,7%
(pixel + k-NN) lên 94,5% (HOG + SVM) và 98,9% (CNN). Pipeline phát hiện dựa trên màu + CNN
tìm được 92,5% biển trên ảnh GTSRB gốc và nhận dạng đúng end-to-end 82,0%.

## 1. Đặt vấn đề và dữ liệu

### 1.1 Bài toán
Nhận dạng biển báo giao thông (Traffic Sign Recognition — TSR) gồm hai việc: **phân loại** một ảnh biển đã
cắt sẵn, và **phát hiện + phân loại** biển trong ảnh đường phố. Đồ án đi qua đủ chuỗi bài học của môn:
không gian màu → xử lý điểm ảnh → lọc/miền tần số/hình thái học → trích đặc trưng → học máy cổ điển →
mạng nơ-ron tích chập → pipeline end-to-end. Mọi con số trong báo cáo được sinh bởi script và lưu ở
`results/tables/*.csv`; chạy lại `run_dayN.ps1` cho ra đúng các số này (seed 42).

### 1.2 Dữ liệu: tập con 15 lớp của GTSRB
GTSRB (German Traffic Sign Recognition Benchmark) có 43 lớp, ~39.000 ảnh train. Đồ án chọn **15 lớp có chủ đích**:
5 biển tròn viền đỏ (giới hạn tốc độ); 4 biển tam giác cảnh báo; 3 biển tròn xanh hiệu lệnh; 3 biển hình đặc biệt. Năm biển tốc độ được chọn vì chúng rất dễ lẫn nhau — đó là nơi phân tích lỗi
có giá trị nhất. Mỗi lớp lấy tối đa 500 ảnh, cắt theo ROI trong file nhãn rồi đưa về 48×48 RGB:
tổng **7.210 ảnh** (lớp "Tốc độ 20" bản gốc chỉ có 210 ảnh).

| nhãn | id GTSRB | tên | nhóm | số ảnh | số track | train (Ngày 1) | test |
|---|---|---|---|---|---|---|---|
| 0 | 0 | Toc do 20 | red_circle | 210 | 7 | 150 | 60 |
| 1 | 1 | Toc do 30 | red_circle | 500 | 74 | 398 | 102 |
| 2 | 2 | Toc do 50 | red_circle | 500 | 75 | 395 | 105 |
| 3 | 4 | Toc do 70 | red_circle | 500 | 66 | 398 | 102 |
| 4 | 5 | Toc do 80 | red_circle | 500 | 62 | 393 | 107 |
| 5 | 11 | Uu tien giao lo ke | triangle | 500 | 44 | 395 | 105 |
| 6 | 13 | Nhuong duong | special | 500 | 72 | 399 | 101 |
| 7 | 14 | STOP | special | 500 | 26 | 391 | 109 |
| 8 | 17 | Cam di nguoc chieu | special | 500 | 37 | 392 | 108 |
| 9 | 18 | Nguy hiem khac | triangle | 500 | 40 | 394 | 106 |
| 10 | 25 | Cong truong | triangle | 500 | 50 | 396 | 104 |
| 11 | 31 | Thu hoang | triangle | 500 | 26 | 398 | 102 |
| 12 | 33 | Re phai phia truoc | blue_circle | 500 | 23 | 378 | 122 |
| 13 | 35 | Chi di thang | blue_circle | 500 | 40 | 397 | 103 |
| 14 | 38 | Di ben phai | blue_circle | 500 | 69 | 400 | 100 |

![8 ảnh ngẫu nhiên của mỗi lớp (kiểm tra bằng mắt id GTSRB đúng biển)](../results/figures/fig_class_samples.png)

*Hình — 8 ảnh ngẫu nhiên của mỗi lớp (kiểm tra bằng mắt id GTSRB đúng biển)* (`results/figures/fig_class_samples.png`)

![Phân bố số ảnh mỗi lớp](../results/figures/fig_class_dist.png)

*Hình — Phân bố số ảnh mỗi lớp* (`results/figures/fig_class_dist.png`)


### 1.3 Cách chia dữ liệu — chống rò rỉ (data leakage)
Mỗi *track* GTSRB là ~30 khung hình liên tiếp của **cùng một tấm biển** khi xe tiến lại gần. Nếu chia
train/test ngẫu nhiên theo ảnh, khung 12 và 13 của cùng tấm biển rơi vào hai phía — gần như cùng một ảnh.
Đồ án chia **theo track, trong từng lớp** (lớp "Tốc độ 20" chỉ có 7 track nên không dùng
`GroupShuffleSplit` toàn cục, vì có thể làm lớp này không có ảnh test).

| Cách chia | Baseline gray-2304 + k-NN(3) |
|---|---|
| Ngẫu nhiên theo ảnh (rò rỉ) | 83,2% |
| **Theo track (đồ án dùng)** | **57,7%** |

Chênh **25,5 điểm** chỉ vì cách chia. Từ Ngày 4 tập train
được tách thêm tập val (cũng theo track): train 4744 / val 930 / **test 1536 ảnh giữ cố định từ Ngày 1** — mọi
mô hình trong báo cáo đều so trên đúng test này; cấu hình luôn được **chọn trên val**, chỉ báo cáo trên test.
Ngoài accuracy, báo cáo **macro F1** (trung bình F1 các lớp, mỗi lớp trọng số như nhau) vì lớp "Tốc độ 20"
ít ảnh hơn: micro F1 bằng accuracy và che mất lớp nhỏ.

## 2. Không gian màu và xử lý điểm ảnh (Bài 1, 1B, 2)

### 2.1 Quy ước kỹ thuật
- **RGB trong bộ nhớ.** OpenCV đọc BGR, matplotlib/scikit-image dùng RGB; repo chỉ đổi đúng một chỗ
  (`b1_data.read_rgb`). Hệ quả: chuyển màu dùng `cv2.COLOR_RGB2HSV` — dùng nhầm `COLOR_BGR2HSV` trên ảnh RGB
  thì màu đỏ thành xanh lam (có test chứng minh).
- **Hue của OpenCV ∈ [0,179]** = độ/2 (giáo trình viết theo độ thì chia đôi).
- **Gamma:** repo dùng $g = f^{\gamma}$ với f ∈ [0,1] (biến `gamma_exponent`): số mũ > 1 làm **tối**,
  < 1 làm **sáng**. Tài liệu khác viết $g = f^{1/\gamma}$ — khi đó γ > 1 lại làm sáng.
- Đổi `astype(np.float32)` **trước** khi chia 255.

### 2.2 Tách màu bằng ngưỡng HSV
Màu đỏ nằm ở **hai đầu** vòng Hue nên mask đỏ = OR của H ∈ [0,10] và H ∈ [170,179]. Nếu chỉ lấy một khoảng,
mỗi lớp mất **11%–34%** số pixel đỏ (đo trên toàn bộ 15 lớp).

| Nhóm biển | % pixel đỏ (2 khoảng) | % pixel đỏ (1 khoảng — sai) | % pixel xanh |
|---|---|---|---|
| blue_circle | 1,9% | 1,5% | 45,6% |
| red_circle | 22,1% | 17,4% | 3,0% |
| special | 33,5% | 26,2% | 2,6% |
| triangle | 17,5% | 13,7% | 3,2% |

![RGB, Gray, mask đỏ, mask xanh cho 3 lớp biển khác màu](../results/figures/fig_color_masks.png)

*Hình — RGB, Gray, mask đỏ, mask xanh cho 3 lớp biển khác màu* (`results/figures/fig_color_masks.png`)

![Các kênh HSV/Lab của biển STOP, lỗi mask đỏ 1 khoảng, biến đổi hình học](../results/figures/fig_color_spaces.png)

*Hình — Các kênh HSV/Lab của biển STOP, lỗi mask đỏ 1 khoảng, biến đổi hình học* (`results/figures/fig_color_spaces.png`)


### 2.3 Cân bằng độ sáng
Đo độ lệch chuẩn của **độ sáng trung bình giữa các ảnh** (càng nhỏ càng đồng đều):

| Phương pháp | Độ sáng TB | Lệch chuẩn giữa các ảnh | Thay đổi | Lệch màu (Δab) |
|---|---|---|---|---|
| goc | 89,2 | 46,4 | 0,0% | 0,00 |
| gamma_e0.5 (sang len) | 140,1 | 39,8 | -14,4% | 4,38 |
| gamma_e2.0 (toi di) | 49,4 | 43,8 | -5,6% | 6,59 |
| auto_gamma | 107,0 | 16,3 | -64,9% | 5,89 |
| equalize_L | 125,9 | 4,5 | -90,3% | 0,74 |
| clahe_L | 103,9 | 39,4 | -15,2% | 0,37 |
| normalize_L | 120,4 | 1,8 | -96,2% | 0,28 |

CLAHE chỉ giảm 15% vì nó **cục bộ**: tăng tương phản trong từng ô
chứ không kéo độ sáng các ảnh về cùng mức. Cân bằng histogram phải làm trên kênh **L (Lab) hoặc V (HSV)**;
làm riêng từng kênh R, G, B làm lệch màu (xem hình).

![Ảnh tối: gamma, equalize từng kênh (SAI), equalize kênh L, CLAHE, normalize](../results/figures/fig_preprocess.png)

*Hình — Ảnh tối: gamma, equalize từng kênh (SAI), equalize kênh L, CLAHE, normalize* (`results/figures/fig_preprocess.png`)


### 2.4 Baseline
Ảnh xám làm phẳng 48×48 = 2304 chiều, k-NN (k=3): **57,68%** (macro F1 56,50%).
Đây là mốc mọi kết quả sau so với.

## 3. Lọc không gian, miền tần số, hình thái học (Bài 3)

### 3.1 Tích chập hay tương quan
`my_conv2d` tự cài bằng vòng lặp hai chế độ. Chế độ `'corr'` khớp `cv2.filter2D` (sai khác lớn nhất
3e-04 trên 7 kernel); chế độ `'conv'` (xoay kernel 180°) khớp
`scipy.ndimage.convolve`. Nghĩa là **`cv2.filter2D` thực chất là tương quan**. Với kernel đối xứng (mean,
Gauss, Laplace) hai phép cho cùng kết quả; với Sobel/Prewitt thì tích chập = **−(tương quan)**
(Sobel x: chênh 728 mức xám). Đề ghi "tính tích chập" mà đáp án không xoay kernel
là đang dùng tương quan.

### 3.2 Khử nhiễu: bộ lọc nào cho loại nhiễu nào (PSNR, dB — cao hơn là tốt hơn)
Thêm nhiễu nhân tạo vào 300 ảnh sạch, đo PSNR/SSIM sau mỗi bộ lọc (`denoise.csv`):

| bộ lọc | Gauss σ=10 | Gauss σ=20 | Gauss σ=30 | muối tiêu 2% | muối tiêu 5% | muối tiêu 10% |
|---|---|---|---|---|---|---|
| none | 28,3 | 22,5 | 19,3 | 21,8 | 17,7 | 14,7 |
| mean3 | 31,2 | 28,4 | 26,1 | 27,9 | 25,0 | 22,3 |
| mean5 | 27,3 | 26,4 | 25,2 | 26,1 | 24,6 | 22,7 |
| gauss5_s1 | 30,9 | 28,6 | 26,6 | 28,2 | 25,5 | 22,9 |
| median3 | 31,4 | 27,6 | 25,0 | 36,2 | 35,1 | 33,0 |
| median5 | 28,7 | 27,0 | 25,5 | 30,2 | 30,0 | 29,5 |
| bilateral | 33,7 | 27,5 | 22,3 | 21,7 | 17,7 | 14,7 |

- **Muối tiêu → median 3×3** thắng tuyệt đối (36,2, 35,1, 33,0 dB ở 2/5/10%).
- Gaussian vẫn cải thiện muối tiêu được 6–8 dB nhưng kém median xa; **bilateral mới là vô dụng** với muối tiêu
  (gần như không đổi) vì điểm muối/tiêu khác màu hẳn lân cận nên trọng số màu giữ nguyên chúng.
- Nhiễu Gauss nhẹ → bilateral; nhiễu Gauss mạnh → Gauss 5×5.

![Khử nhiễu Gauss σ=20 và muối tiêu 5% bằng các bộ lọc](../results/figures/fig_denoise.png)

*Hình — Khử nhiễu Gauss σ=20 và muối tiêu 5% bằng các bộ lọc* (`results/figures/fig_denoise.png`)


### 3.3 Miền tần số
DFT → `fftshift` (đưa thành phần DC về tâm) → nhân mặt nạ → `ifftshift` → DFT ngược. Phổ biên độ xem ở thang
log(1+|F|). Lọc thông thấp **lý tưởng** gây gợn sóng (hiện tượng Gibbs): vọt lố 6,8–9,1%
quanh cạnh; lọc **Gauss** gần như không (0,29%).
Hai lỗi hay gặp: quên `fftshift` thì mặt nạ tròn ở tâm giữ lại tần số **cao** nhất (mất DC — thành lọc thông cao);
quên `ifftshift` thì (với ảnh kích thước chẵn) phần thực thành **bàn cờ đổi dấu** (−1)^(x+y) — không phải "đảo 4 góc".

![Phổ biên độ, lọc lý tưởng/Gauss thông thấp/thông cao, hai lỗi shift](../results/figures/fig_dft.png)

*Hình — Phổ biên độ, lọc lý tưởng/Gauss thông thấp/thông cao, hai lỗi shift* (`results/figures/fig_dft.png`)

![Lát cắt qua một cạnh: ideal LP vọt lố (Gibbs), Gauss LP thì không](../results/figures/fig_ringing.png)

*Hình — Lát cắt qua một cạnh: ideal LP vọt lố (Gibbs), Gauss LP thì không* (`results/figures/fig_ringing.png`)


### 3.4 Hình thái học làm sạch mask màu
"Vùng rác" = mọi vùng liên thông trừ vùng lớn nhất. Trung bình trên toàn bộ ảnh:

| Phép | Vùng rác | Giảm | Giữ lại diện tích vùng chính |
|---|---|---|---|
| raw | 5,02 | 0% | 100% |
| erode | 1,80 | 64% | 54% |
| open | 1,16 | 77% | 81% |
| open+close | 0,97 | 81% | 83% |

Erosion cũng xóa được đốm nhưng **teo vật thể chính** (chỉ còn 54%).
**Opening = erosion rồi dilation** xóa đốm mà giữ được nhiều diện tích hơn — vì thế đồ án dùng opening cho mask biển.
Lưu ý ở ảnh 48×48 opening cũng chỉ giữ ~81% (viền đỏ chỉ dày ~3 px),
nên khi đo hình dạng ở Ngày 6 phải làm ở độ phân giải gốc. Otsu trên ảnh xám chỉ tách sáng/tối, không tách được biển theo màu.

![Mask thô, erosion, opening, opening+closing, Otsu](../results/figures/fig_morph.png)

*Hình — Mask thô, erosion, opening, opening+closing, Otsu* (`results/figures/fig_morph.png`)


### 3.5 Ablation: tiền xử lý nào giúp k-NN
Hàm `preprocess(img, cfg)` có cờ bật/tắt từng bước (thứ tự: khử nhiễu → gamma → tương phản):

| thí nghiệm | accuracy | so với baseline |
|---|---|---|
| pre_equalize | 81,77% | +24,1 |
| pre_median3_normalize | 80,60% | +22,9 |
| pre_median3_equalize | 80,27% | +22,6 |
| pre_normalize | 80,21% | +22,5 |
| pre_auto_gamma | 73,70% | +16,0 |
| pre_clahe | 70,38% | +12,7 |
| pre_median3 | 58,53% | +0,9 |
| pre_gauss5 | 58,07% | +0,4 |
| baseline_gray2304_knn3 | 57,68% | +0,0 |

**Kết luận:** với ảnh GTSRB, nguồn lỗi chính của k-NN trên pixel là **chênh lệch độ sáng giữa các ảnh**, không phải
nhiễu: equalize kênh L đưa 57,7% → **81,8%**, còn khử nhiễu chỉ thêm
dưới 1 điểm (thêm median trước equalize còn làm giảm: 80,3%).

## 4. Trích đặc trưng (Bài 4, 4A→4F)

### 4.1 Số chiều — tính tay rồi đối chiếu code
| đặc trưng | cách tính tay | tính tay | code trả về |
|---|---|---|---|
| HOG 48×48 | 48/8=6 ô -> 6−2+1=5 block -> 5·5·2·2·9 | 900 | 900 |
| HOG 64×128 | 8×16 ô -> 7×15 block × 36 | 3780 | 3780 |
| HOG 32×32 (bẫy) | 4×4 ô -> 3×3 block × 36 | 324 | 324 |
| LBP nri_uniform 1 ô | P(P−1)+2 + 1 = 58 + 1 | 59 | 59 |
| LBP nri_uniform 3×3 | 9 × 59 | 531 | 531 |
| LBP uniform 3×3 (bẫy) | 9 × (P+2) = 9 × 10 | 90 | 90 |
| LBP default 1 ô | 2^8 | 256 | 256 |
| HSV 32 bin | 3 × 32 | 96 | 96 |
| HOG+LBP+HSV | 900 + 531 + 96 | 1527 | 1527 |

Cả 9 dòng khớp. Cách suy HOG: ảnh 48 / ô 8 px = 6 ô mỗi chiều; block 2×2 ô trượt từng ô → 6−2+1 = 5 block
mỗi chiều; mỗi block 2·2 ô × 9 hướng = 36 số → 5·5·36 = **900**. Ảnh 32×32 chỉ còn 324 chiều — vì vậy mọi ảnh
được resize cố định 48×48 từ Ngày 1.

**Bẫy LBP của scikit-image:** `method="uniform"` là bản **bất biến quay**, chỉ P+2 = 10 mã; muốn đúng 59 bin như
slide (58 mẫu uniform + 1 bin gộp) phải dùng `method="nri_uniform"`. Histogram mỗi ô được chuẩn hóa tổng = 1.

### 4.2 Đặc trưng nào mang thông tin (k-NN, chia theo track)
| Đặc trưng | Số chiều | Accuracy |
|---|---|---|
| hog | 900 | 92,3% |
| lbp | 531 | 73,4% |
| lbp_uniform10 | 90 | 53,2% |
| hsv | 96 | 26,6% |
| all | 1.527 | 88,5% |

Dùng nhầm LBP `uniform` làm tụt 73,4% → 53,2%.
Ghép cả ba khối **kém hơn** HOG một mình với k-NN, vì mọi chiều đóng góp ngang nhau vào khoảng cách Euclid nên
631 chiều LBP+HSV yếu làm loãng HOG.

![Trực quan hóa HOG 900 chiều (6×6 ô 8×8)](../results/figures/fig_hog.png)

*Hình — Trực quan hóa HOG 900 chiều (6×6 ô 8×8)* (`results/figures/fig_hog.png`)

![Mã LBP nri_uniform vs uniform, vector 531 chiều](../results/figures/fig_lbp.png)

*Hình — Mã LBP nri_uniform vs uniform, vector 531 chiều* (`results/figures/fig_lbp.png`)


### 4.3 Canny, Harris và hình dạng biển
`cv2.cornerHarris` dùng **bản gốc Harris & Stephens** $R = \det S - \kappa\,(\operatorname{trace} S)^2$ (κ ∈ [0,04; 0,15])
— code tự cài khớp OpenCV. Bản Noble $R = \det S / (\operatorname{trace} S + \varepsilon)$ bỏ κ. Đề cho κ → bản gốc.
Sobel Kx: "Gx — đạo hàm theo x, làm nổi biên dọc" (hai cách gọi không mâu thuẫn).

Đếm góc theo cách thường dạy (ngưỡng 0,01·R.max trên ảnh xám) cho 13–17 "góc" ở mọi hình vì chữ số, mũi tên
bên trong biển; tệ hơn, trên một **hình tròn hoàn hảo** nó vẫn ra góc vì R.max ≈ 0 (sai số số học). Đồ án đếm
trên **bao lồi của mask màu** (phóng ×4, khử răng cưa), ngưỡng **tuyệt đối** hiệu chỉnh theo tam giác chuẩn, có NMS:

| Hình | Số ảnh | Harris ảnh xám (0,01·Rmax) | Harris bao lồi (ngưỡng tuyệt đối) | Số đỉnh đa giác |
|---|---|---|---|---|
| triangle | 1.792 | 13,8 | 2,21 | 3,7 |
| inv_triangle | 460 | 13,1 | 2,20 | 3,7 |
| circle | 3.961 | 13,6 | 0,92 | 5,9 |
| octagon | 494 | 17,4 | 0,31 | 7,2 |

Tam giác tách được khỏi tròn/bát giác; **tròn và bát giác thì không** ở 48 px: góc 135° của bát giác quá tù
(bát giác tổng hợp hoàn hảo cũng ra 0 góc), và số đỉnh đa giác chồng lấn.

![Đếm góc trên hình tổng hợp và trên bao lồi mask của biển thật](../results/figures/fig_corners.png)

*Hình — Đếm góc trên hình tổng hợp và trên bao lồi mask của biển thật* (`results/figures/fig_corners.png`)


### 4.4 SIFT
Trên ảnh 48×48 SIFT vẫn tìm được trung bình 21,4 keypoint (7,9% ảnh không có keypoint).
SIFT không được dùng làm đặc trưng phân loại vì (a) số keypoint thay đổi theo ảnh — không có vector độ dài cố định
nếu không thêm bag-of-words; (b) SIFT khớp **cùng một vật thể**, không khớp **cùng loại biển**. Minh họa:
biển mẫu khớp vào chính nó bị xoay 25°, thu 0,7: **27 inlier RANSAC**, tìm đúng khung;
khớp vào biển "50" thật của Việt Nam (phông chữ, viền khác): 0 inlier.

![Khớp SIFT: biển Việt Nam (trên) và bản sao xoay của biển mẫu (dưới)](../results/figures/fig_sift.png)

*Hình — Khớp SIFT: biển Việt Nam (trên) và bản sao xoay của biển mẫu (dưới)* (`results/figures/fig_sift.png`)


## 5. Học máy cổ điển (Bài 5, 5A→5C)

Mọi mô hình là `make_pipeline(StandardScaler(), clf)` → bộ chuẩn hóa chỉ học mean/std từ train.

### 5.1 Bảng chính: 5 bộ phân loại × 4 tổ hợp đặc trưng (test accuracy / macro F1)
| đặc trưng | logreg | gauss_nb | knn3 | svm_rbf | random_forest |
|---|---|---|---|---|---|
| color_hsv | 30,5% / 29,5% | 26,5% / 22,4% | 24,3% / 23,4% | 28,6% / 25,7% | 35,1% / 32,1% |
| lbp | 88,1% / 86,0% | 77,8% / 75,8% | 70,4% / 67,9% | 88,2% / 85,6% | 90,6% / 88,0% |
| hog | 93,9% / 93,1% | 89,1% / 88,8% | 90,0% / 89,5% | 94,5% / 94,1% | 94,2% / 93,3% |
| hog_lbp_hsv | 95,0% / 94,1% | 86,5% / 86,4% | 86,5% / 85,3% | 94,9% / 93,7% | 94,7% / 93,7% |

**Màu, kết cấu hay hình dạng?** Hình dạng (HOG) ≈ 94%, kết cấu (LBP) ≈ 88%, màu (HSV) ≈ 30%. Màu chỉ cho biết
biển thuộc *nhóm* nào (đỏ/xanh), không phân biệt "50" với "80". Cấu hình tốt nhất **theo val** là
`random_forest__hog` (val macro F1 96,5%, test 94,2%).

- **Gaussian Naive Bayes** giả định các chiều độc lập — sai với HOG (bin cạnh nhau tương quan mạnh) nên kém SVM
  (89,1% vs 94,5%), dù không thảm hại.
- **k-NN và lời nguyền số chiều:** ghép thêm LBP+HSV làm k-NN tụt 90,0% →
  86,5%; thời gian dự đoán vẫn nhỏ (0,12 ms/ảnh) ở quy mô này.
- **Chuẩn hóa với SVM-RBF:** các đặc trưng của đồ án đã chuẩn hóa sẵn nên SVM không scaler vẫn
  94,9%. Bẫy xuất hiện khi các khối **khác thang đo**: ghép HOG với
  histogram HSV để dạng số đếm (quên chia tổng) → không scaler **29,9%**,
  có scaler 94,4%.

### 5.2 GridSearchCV cho SVM (GroupKFold 5 fold theo track, trên train)
| Đặc trưng | C tốt nhất | gamma tốt nhất | CV macro F1 | gamma = 0,01 (tệ nhất) |
|---|---|---|---|---|
| hog | 10 | scale | 95,3% | 44,2% |
| hog_lbp_hsv | 10 | scale | 94,4% | 0,8% |

`gamma='scale'` = 1/(số chiều · phương sai) ≈ 0,001 với dữ liệu đã chuẩn hóa; gamma = 0,01 làm hạt nhân RBF quá
hẹp, mọi điểm "xa" nhau → mô hình sập.

### 5.3 PCA và K-means
- **PCA 100 chiều** (giữ 80,5% phương sai): SVM 94,5% → 94,3%,
  dự đoán nhanh 8,7×, mô hình nhỏ 8,3×.
- **K-means k = 15** so với nhãn thật (ARI — Adjusted Rand Index; 0 = ngẫu nhiên, 1 = trùng khớp):

| Đặc trưng | ARI với lớp | NMI với lớp | NMI với độ sáng (3 mức) |
|---|---|---|---|
| color_hsv | 0,061 | 0,170 | 0,280 |
| lbp | 0,462 | 0,638 | 0,062 |
| hog | 0,517 | 0,733 | 0,030 |
| hog_lbp_hsv | 0,549 | 0,746 | 0,075 |

Học không giám sát phân nhóm theo **thứ mà đặc trưng mã hóa**: trên màu, cụm bám theo độ sáng (ARI với lớp chỉ
0,06); trên HOG thì khôi phục khá nhiều cấu trúc lớp (ARI 0,52) —
nhưng vẫn kém xa có giám sát.

![PCA 2D: màu (trái) không tách nhóm, HOG (giữa) tách rõ 4 nhóm hình](../results/figures/fig_pca.png)

*Hình — PCA 2D: màu (trái) không tách nhóm, HOG (giữa) tách rõ 4 nhóm hình* (`results/figures/fig_pca.png`)

![Các cụm K-means trên HOG](../results/figures/fig_kmeans.png)

*Hình — Các cụm K-means trên HOG* (`results/figures/fig_kmeans.png`)


### 5.4 Phân tích lỗi
![Confusion matrix của cấu hình tốt nhất theo val](../results/figures/fig_cm.png)

*Hình — Confusion matrix của cấu hình tốt nhất theo val* (`results/figures/fig_cm.png`)


10 cặp (thật → đoán) bị lẫn nhiều nhất:

| thật | đoán | số ảnh | % của lớp thật |
|---|---|---|---|
| Toc do 50 | Toc do 80 | 14 | 13,3 |
| Toc do 20 | Toc do 30 | 12 | 20,0 |
| Toc do 20 | Toc do 80 | 12 | 20,0 |
| Toc do 80 | Toc do 50 | 10 | 9,3 |
| Toc do 30 | Toc do 50 | 8 | 7,8 |
| Toc do 50 | Toc do 30 | 6 | 5,7 |
| Uu tien giao lo ke | Cong truong | 5 | 4,8 |
| Toc do 30 | Toc do 80 | 4 | 3,9 |
| Toc do 20 | Toc do 70 | 3 | 5,0 |
| Toc do 80 | Toc do 30 | 2 | 1,9 |

**9/10 cặp là giữa các biển tốc độ** — chúng cùng hình tròn viền đỏ, chỉ khác 1–2 chữ số ở giữa,
và ở 48 px với ảnh mờ/tối thì chữ số mất nét (xem ảnh các ca sai).

![Ảnh các ca sai của 10 cặp lẫn nhiều nhất](../results/figures/fig_errors.png)

*Hình — Ảnh các ca sai của 10 cặp lẫn nhiều nhất* (`results/figures/fig_errors.png`)


## 6. Mạng nơ-ron và CNN (Bài 6)

### 6.1 Kiến trúc và số tham số
Đầu vào 3×48×48; 3 block conv-BN-ReLU (2+2+1 lớp conv 3×3), mỗi block kết thúc bằng max pooling 2×2:
48 → 24 → 12 → 6. Đầu ra 128×6×6 = 4608 → FC 256 → FC 15.

| tầng | loại | công thức | tính tay | PyTorch |
|---|---|---|---|---|
| features.0 | Conv2d | 32×3×3×3 + 32 | 896 | 896 |
| features.1 | BatchNorm2d | 2×32 (γ, β) | 64 | 64 |
| features.3 | Conv2d | 32×32×3×3 + 32 | 9.248 | 9.248 |
| features.4 | BatchNorm2d | 2×32 (γ, β) | 64 | 64 |
| features.7 | Conv2d | 64×32×3×3 + 64 | 18.496 | 18.496 |
| features.8 | BatchNorm2d | 2×64 (γ, β) | 128 | 128 |
| features.10 | Conv2d | 64×64×3×3 + 64 | 36.928 | 36.928 |
| features.11 | BatchNorm2d | 2×64 (γ, β) | 128 | 128 |
| features.14 | Conv2d | 128×64×3×3 + 128 | 73.856 | 73.856 |
| features.15 | BatchNorm2d | 2×128 (γ, β) | 256 | 256 |
| head.2 | Linear | 4608×256 + 256 | 1.179.904 | 1.179.904 |
| head.4 | Linear | 256×15 + 15 | 3.855 | 3.855 |
| TỔNG |  |  | 1.323.823 | 1.323.823 |

Tổng **1.323.823** tham số. Tầng fc1 chiếm 1.179.904 ≈ **89,1%**, toàn bộ 5 lớp conv chỉ ~139 nghìn.
Lưu ý: bảng tính tay trong tài liệu ghi 1.323.183 vì **bỏ sót 640 tham số γ, β của 5 lớp BatchNorm**.
Biến thể **GAP** (Global Average Pooling thay Flatten + FC 256) chỉ còn **141.999** tham số — ít hơn
9,3 lần.

### 6.2 Huấn luyện
Cùng splits như Ngày 4 (cùng test 1536 ảnh). Adam (lr 10⁻³), batch 64, tối đa 25 epoch, early stopping theo val loss
(patience 5). Augmentation **chỉ cho train**: xoay ±15°, dịch 10%, độ sáng/tương phản ±30% — **không lật ngang**
(biển "đi bên phải" lật thành "đi bên trái" = tự tạo nhãn sai). Chuẩn hóa bằng mean/std của **tập train**, không dùng
số ImageNet. Đánh giá trong `model.eval()` + `torch.no_grad()` (nếu quên, BatchNorm và Dropout vẫn ở chế độ train).

![Augmentation: 4 ảnh gốc và 4 phiên bản biến đổi mỗi ảnh](../results/figures/fig_augment.png)

*Hình — Augmentation: 4 ảnh gốc và 4 phiên bản biến đổi mỗi ảnh* (`results/figures/fig_augment.png`)

![Loss/accuracy train và val; đường chấm = epoch có val loss nhỏ nhất](../results/figures/fig_curves.png)

*Hình — Loss/accuracy train và val; đường chấm = epoch có val loss nhỏ nhất* (`results/figures/fig_curves.png`)


CNN FC: test **98,89%** (macro F1 98,64%), tốt nhất ở epoch
10. CNN GAP: 97,66%, hội tụ chậm hơn (epoch 17).
MLP 1 tầng ẩn 256 trên HOG (cầu nối Bài 5 → 6): 94,73%.

![Confusion matrix của CNN FC](../results/figures/fig_cm_cnn.png)

*Hình — Confusion matrix của CNN FC* (`results/figures/fig_cm_cnn.png`)


### 6.3 Đánh đổi độ chính xác / tốc độ / kích thước (CPU, suy luận từng ảnh)
| mô hình | accuracy | macro F1 | tham số / SV | kích thước | ms/ảnh (gồm trích đặc trưng) | thời gian train |
|---|---|---|---|---|---|---|
| svm_rbf_tuned__hog | 94,5% | 94,1% | 2.302 vector hỗ trợ | 16,33 MB | 2,35 | 1,2 s |
| mlp256__hog | 94,7% | 94,3% | 234.511 | 3,61 MB | 1,58 | 4,0 s |
| cnn_fc | 98,9% | 98,6% | 1.323.823 | 5,06 MB | 1,91 | 315,8 s |
| cnn_gap | 97,7% | 97,3% | 141.999 | 0,56 MB | 1,77 | 362,3 s |

CNN FC hơn SVM tốt nhất **4,4 điểm** mà không chậm hơn
(SVM phải trích HOG trước). CNN GAP là lựa chọn gọn nhất: 0,56 MB, chỉ kém FC
1,2 điểm. SVM-RBF lưu toàn bộ vector hỗ trợ nên mô hình
lớn nhất. Đổi lại, CNN tốn ~5 phút huấn luyện so với ~1 giây của SVM.

## 7. Pipeline phát hiện end-to-end

### 7.1 Thiết kế (`src/detect.py`)
1. Mask HSV đỏ (2 khoảng Hue) và xanh ở **độ phân giải gốc**, có cân bằng kênh V;
2. Opening (bỏ đốm) + closing, rồi **nối các mảnh viền** bị đứt (dilate 3×3 × 2 trước khi tách vùng);
3. Vùng liên thông, lọc theo diện tích, tỉ lệ cạnh và *extent* = diện tích bao lồi / diện tích hộp bao
   (tròn ≈ 0,785, tam giác ≈ 0,5, **hình chữ nhật ≈ 1** → loại các khúc cột sơn đỏ–trắng);
4. Cắt vùng vuông → 48×48 → CNN → bỏ dự đoán có xác suất softmax < 0,9 → NMS (IoU 0,3).
Mất trung bình 6,3 ms/ảnh GTSRB trên CPU.

**Toàn bộ tham số bước 1–4 được chọn trên ảnh GTSRB gốc của tập val** (ảnh gốc còn ~10% lề, ROI trong file nhãn
là hộp chuẩn để đo IoU), không theo test và không theo ảnh đường phố:

| biến thể (chọn trên val) | tìm được biển (IoU ≥ 0,5) | đúng end-to-end |
|---|---|---|
| thô (Ngày 1) | 63,1% | 57,7% |
| join=1 | 67,6% | 58,8% |
| join=2 | 72,6% | 60,0% |
| cân bằng V | 72,0% | 64,5% |
| nới S/V | 76,6% | 66,6% |
| join=2 + nới S/V | 87,1% | 66,7% |
| join=2 + nới S/V + cân bằng V | 89,0% | 68,5% |
| join=2 + nới S/V + cân bằng V, pad=-0.15 | 89,0% | 71,8% |
| join=2 + nới S/V + cân bằng V, pad=-0.10 | 89,0% | 79,1% |
| join=2 + nới S/V + cân bằng V, pad=+0.00 | 89,0% | 75,3% |
| join=2 + nới S/V + cân bằng V, pad=+0.10 | 89,0% | 57,2% |

![Các bước pipeline trên một ảnh đường phố](../results/figures/fig_detect_pipeline.png)

*Hình — Các bước pipeline trên một ảnh đường phố* (`results/figures/fig_detect_pipeline.png`)


### 7.2 Kết quả trên ảnh GTSRB gốc của tập test (1.536 ảnh)
| Nhóm | Tìm được biển (IoU ≥ 0,5) | Đúng end-to-end | CNN trên ROI chuẩn |
|---|---|---|---|
| ALL | 92,5% | 82,0% | 98,9% |
| blue_circle | 96,3% | 90,8% | 100,0% |
| red_circle | 91,6% | 77,1% | 97,1% |
| special | 89,6% | 77,0% | 100,0% |
| triangle | 92,6% | 84,7% | 99,3% |

Khi được đưa đúng ROI chuẩn, CNN đúng 98,9%; end-to-end chỉ còn 82,0%.
**Nút thắt là bước tìm và cắt vùng, không phải bộ phân loại.**

### 7.3 So sánh cấu hình (cùng test GTSRB + cùng ảnh đường phố)
| cấu hình | GTSRB: tìm được biển | GTSRB: đúng end-to-end | đường phố TP | FP | FN |
|---|---|---|---|---|---|
| a) Ngày 1: HSV gốc, CNN 15 lớp | 68,0% | 64,4% | 5 | 15 | 2 |
| b) ứng viên chỉnh trên val, CNN 15 lớp (CẤU HÌNH CUỐI) | 92,5% | 82,0% | 5 | 17 | 2 |
| c) b + luật màu nhất quán | 92,5% | 77,1% | 5 | 15 | 2 |
| d) b + CNN tập mở 16 lớp (thí nghiệm) | 92,5% | 79,0% | 3 | 11 | 4 |

- Nới ngưỡng S/V + nối mảnh viền đưa tỉ lệ tìm được biển từ 68,0% lên
  92,5%.
- Luật "màu ứng viên phải khớp màu lớp dự đoán" làm **giảm** độ chính xác trên val nên bị tắt; luật hình dạng theo
  extent cũng bị bỏ (trên val extent biển tròn và tam giác chồng lấn vì mask thật thường khuyết).
- **CNN tập mở 16 lớp** (15 lớp + lớp "khác" gồm 28 lớp GTSRB còn lại): từ chối đúng 98,8%
  biển GTSRB lạ mà chỉ mất 1,2 điểm trên 15 lớp. Nhưng trên ảnh Việt Nam
  nó từ chối nhầm cả biển thật (TP giảm) — mô hình học "biển Đức lạ" chứ không học "biển lạ" nói chung
  (**domain shift**). Vì vậy cấu hình cuối vẫn dùng CNN 15 lớp.

### 7.4 Ảnh đường phố thật
6 ảnh có biển thuộc 15 lớp và 7 ảnh chỉ có biển ngoài 15 lớp (để đo báo động nhầm):

| ảnh | biển thật | dự đoán (≥ 0,9) | TP | FP | FN |
|---|---|---|---|---|---|
| street_01.jpg | Toc do 50 | - | 0 | 0 | 1 |
| street_02.jpg | Toc do 20 | Toc do 20 0.99 | 1 | 0 | 0 |
| street_03.jpg | STOP | Re phai phia truoc 1.00 | 0 | 1 | 1 |
| street_04.jpg | Toc do 70 | Toc do 70 1.00 | 1 | 0 | 0 |
| street_05.jpg | Toc do 80 | Toc do 80 1.00; Cam di nguoc chieu 1.00; Di ben phai 0.96; Nhuong duong 0.91 | 1 | 3 | 0 |
| street_06.jpg | Cam di nguoc chieu;Di ben phai | Cam di nguoc chieu 1.00; Cam di nguoc chieu 1.00; Di ben phai 0.94 | 2 | 0 | 0 |

![Kết quả trên ảnh đường phố: hộp xanh = giữ lại, hộp xám = ứng viên bị loại](../results/figures/fig_detect_street.png)

*Hình — Kết quả trên ảnh đường phố: hộp xanh = giữ lại, hộp xám = ứng viên bị loại* (`results/figures/fig_detect_street.png`)


Các kiểu lỗi quan sát được: (1) **trời xanh** có Hue gần trùng biển xanh, chỉ khác độ bão hòa, nên biển xanh có thể
dính vào bầu trời; (2) khúc cột sơn đỏ–trắng nhỏ; (3) **biển cấm của Việt Nam không có trong GTSRB** (cấm xe tải,
cấm taxi…) bị gán lớp với xác suất ≈ 1,00; (4) **STOP dạng tròn** cầm tay không được nhận vì mô hình chỉ học STOP
bát giác. Với chỉ 7 biển thuộc 15 lớp, ảnh đường phố chỉ dùng để minh họa định tính;
con số định lượng đáng tin là phần GTSRB ở 7.2.

## 8. Đối chiếu tài liệu môn học với thực nghiệm

Trong quá trình làm, mọi khẳng định của tài liệu đều được kiểm chứng bằng code. Các chỗ không khớp:

| Tài liệu nói | Thực nghiệm | Nguồn |
|---|---|---|
| Gaussian gần như vô dụng với muối tiêu | Gaussian vẫn +6–8 dB; bộ lọc vô dụng là bilateral | `denoise.csv` |
| Quên ifftshift thì ảnh bị đảo 4 góc | Ảnh × (−1)^(x+y): bàn cờ đổi dấu; quên fftshift mới làm sai bộ lọc | test + `fig_dft.png` |
| Opening giữ gần nguyên kích thước vật thể | Ở 48×48 chỉ giữ ~81% (erosion 54%) | `morph.csv` |
| Đếm góc: ngưỡng 0,01·R.max rồi gộp điểm | Ra góc cả trên hình tròn hoàn hảo; cần ngưỡng tuyệt đối trên bao lồi | `corners_*.csv` |
| SIFT tìm được rất ít keypoint trên ảnh nhỏ | TB ~21 keypoint/ảnh 48×48; lý do thật: không có vector cố định, khớp vật thể chứ không khớp loại | `sift_*.csv` |
| SVM-RBF không chuẩn hóa học gần như ngẫu nhiên | Chỉ đúng khi các khối đặc trưng khác thang đo | `results.csv` |
| k-NN 1527 chiều chạy rất chậm | Nhanh ở quy mô này; lời nguyền số chiều thể hiện ở độ chính xác | `results.csv` |
| K-means phân nhóm theo màu/độ sáng | Đúng với HSV, sai với HOG (ARI ~0,5) | `kmeans.csv` |
| SignNet có 1.323.183 tham số | 1.323.823 — bảng bỏ sót 640 tham số BatchNorm | `cnn_params.csv` |
| Dùng GroupShuffleSplit toàn cục | Lớp Tốc độ 20 chỉ 7 track → chia theo track trong từng lớp | `b1_data.track_split` |

## 9. Kết luận, hạn chế và hướng phát triển

### 9.1 Kết luận
| Mốc | Test accuracy |
|---|---|
| Baseline pixel + k-NN | 57,7% |
| + cân bằng histogram kênh L | 81,8% |
| HOG + SVM-RBF | 94,5% |
| CNN GAP (142 nghìn tham số) | 97,7% |
| **CNN FC (1,32 triệu tham số)** | **98,9%** |
| Pipeline phát hiện + phân loại trên ảnh GTSRB gốc | 82,0% |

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

## 10. Phụ lục: tái lập kết quả

```powershell
cd tsr-project
powershell -ExecutionPolicy Bypass -File run_day1.ps1   # ... run_day6.ps1, mỗi script kết thúc bằng pytest
.\.venv\Scripts\python src\make_report.py              # sinh lại báo cáo này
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
