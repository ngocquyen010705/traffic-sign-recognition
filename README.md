# TSR — Nhận dạng biển báo giao thông từ video (GTSRB, 15 lớp)

> **Chạy và đọc kết quả test:** xem [`TESTING.md`](TESTING.md).

## Cài đặt (một lần, không chỉnh lại)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
Dữ liệu gốc: `GTSRB_Final_Training_Images.zip` (INI Benchmark,
https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip)
giải nén vào `data/raw/` → `data/raw/GTSRB/Final_Training/Images/000xx/`.

## Chạy trên video
```powershell
.\.venv\Scripts\python src\video.py --input data\videos\video_02.mp4      # 1 video, cấu hình config\config.json
.\.venv\Scripts\python src\video_eval.py --videos video_02 video_03        # so với ground truth (cần đã chạy cả hai video)
.\run_video.ps1                                                            # chạy lại toàn bộ phần video + báo cáo Word
.\run_video.ps1 -Train                                                     # như trên, kèm huấn luyện và chọn ngưỡng lại
```
Kết quả trong `outputs/`: `<tên>_annotated.mp4`, `<tên>_detections.csv` (từng khung), `<tên>_events.csv` (từng biển),
`<tên>_summary.json`, `evidence/*.jpg`. Thêm `--no-video` để không ghi MP4, `--max-frames N` để chạy thử nhanh.

```
tsr-project/
├── config/             config.json (bản cuối), baseline.json (trước cải tiến), thu_lan1.json, thu_lan2.json (cải tiến lần 1, 2)
├── data/
│   ├── videos/         video_01..03.mp4, src/ (bản gốc 1080p), labels/ (ground truth)
│   ├── subset/         ảnh GTSRB 15 lớp đã cắt, cách chia train/val/test
│   ├── models/         trọng số CNN, SVM
│   ├── raw/            GTSRB gốc
│   └── street/         ảnh đường phố
├── src/                mã nguồn (bảng bên dưới)
├── tests/              pytest, xem TESTING.md
├── outputs/            kết quả video; baseline/, thu_lan1/, thu_lan2/ để so sánh
├── results/            tables/*.csv, figures/
├── report/             bao_cao.docx (theo các mục trong mẫu của giảng viên), mau/, report.docx, qa.docx
├── run_video.ps1, run_day1..7.ps1
└── requirements.txt
```

| File | Việc |
|---|---|
| `src/video.py` | đọc config, tìm biển từng khung, theo dõi, bỏ phiếu lớp, xuất MP4/CSV/ảnh bằng chứng |
| `src/b6_video.py` | cắt ảnh nền khó từ video_01 (`--mine`) và huấn luyện CNN 16 lớp cho video |
| `src/tune_video.py` | chọn cách kết hợp mô hình, `conf`, `min_hits`, `stitch_gap` trên video_01 và tập val GTSRB |
| `src/refine_labels.py` | nội suy nhãn giữa các khung mốc bằng so khớp mẫu |
| `src/video_eval.py` | precision, recall, F1 theo sự kiện và theo khung |
| `src/bench_fps.py` | đo FPS từng cấu hình → `results/tables/video_fps.csv` |
| `src/make_bao_cao.py` | sinh báo cáo Word → `report/bao_cao.docx` (ghi đè file cũ, sao lưu trước nếu đã sửa tay) |

**Tham số trong `config/config.json`:** `roi` = [trái, trên, phải, dưới] theo tỉ lệ khung hình; `detect` = ngưỡng màu, diện tích,
`conf`; `extra_passes` = các lượt ngưỡng bổ sung; `model` = tên một mô hình hoặc danh sách mô hình 16 lớp để lấy trung bình xác suất; `track` = `min_hits`, `max_age`, `stitch_gap` (tính theo video 25 FPS), `min_size_px`.
Khóa sai tên hoặc ROI sai sẽ báo lỗi ngay khi nạp.

**Dữ liệu video:** video_01 dùng để phát triển, video_02 và video_03 để kiểm thử. Tác giả Christoph Waghubinger (Lewenstein),
Wikimedia Commons, giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); đã đổi sang MP4 720p. Video kết quả
phát hành lại phải ghi tên tác giả và giữ cùng giấy phép.

| File | Nguồn |
|---|---|
| `video_01.mp4` | https://commons.wikimedia.org/wiki/File:Gruenburger_Ortsdurchfahrt_-_Video_1.webm |
| `video_02.mp4` | https://commons.wikimedia.org/wiki/File:Fahrt_zum_PEK_Steyr_2024.webm |
| `video_03.mp4` | https://commons.wikimedia.org/wiki/File:Fahrt_auf_der_Steyrtalstrasse_in_Gruenburg_1.webm |

## Chạy lại toàn bộ Ngày 1
```powershell
.\run_day1.ps1
```

## Quy ước toàn repo
| Vấn đề | Quy ước |
|---|---|
| Thứ tự kênh | **RGB** trong bộ nhớ. Chỉ `b1_data.read_rgb` / `write_rgb` đổi BGR↔RGB. Vì vậy chuyển màu dùng `COLOR_RGB2*`, không `COLOR_BGR2*`. |
| Hue | Thang OpenCV **[0,179]** = độ/2 |
| Gamma | **g = f^gamma_exponent**, f∈[0,1]: số mũ >1 làm tối, <1 làm sáng. (Dạng g = f^(1/γ) ⇒ gamma_exponent = 1/γ.) |
| Float | `astype(np.float32)` **trước**, rồi `/255` |
| Ảnh màu | Cân bằng histogram / CLAHE chỉ trên kênh **L** (Lab) hoặc **V** (HSV) |
| Chia train/test | **Theo track** (mỗi track ≈ 30 khung của cùng một biển thật) → không rò rỉ |
| Con số báo cáo | Chỉ lấy từ `results/tables/*.csv` do script sinh ra |

## 15 lớp
| Nhãn | GTSRB id | Tên | Nhóm |
|---|---|---|---|
| 0, 1, 2, 3, 4 | 0, 1, 2, 4, 5 | Tốc độ 20 / 30 / 50 / 70 / 80 | tròn viền đỏ |
| 5 | 11 | Ưu tiên giao lộ kế | tam giác |
| 6 | 13 | Nhường đường | đặc biệt (tam giác ngược) |
| 7 | 14 | STOP | đặc biệt (bát giác) |
| 8 | 17 | Cấm đi ngược chiều | đặc biệt |
| 9, 10, 11 | 18, 25, 31 | Nguy hiểm khác, Công trường, Thú hoang | tam giác |
| 12, 13, 14 | 33, 35, 38 | Rẽ phải phía trước, Chỉ đi thẳng, Đi bên phải | tròn xanh |

Nhãn 0..14 gán theo thứ tự tăng dần của id gốc — xem `data/subset/classes.csv`.

## Bản đồ file ↔ bài
| File | Bài | Nội dung |
|---|---|---|
| `src/b1_data.py` | 1, 1B | đọc ảnh (RGB), lọc 15 lớp, cắt ROI, 48×48, chia theo track, `splits.json` |
| `src/b2_color.py` | 2 | RGB↔HSV↔Lab↔Gray, mask đỏ (2 khoảng Hue) / xanh, affine, phối cảnh |
| `src/b3_preprocess.py` | 2, 3 | gamma, equalize, CLAHE, tích chập, khử nhiễu, DFT, Otsu, hình thái học, `preprocess(img, cfg)` |
| `src/b4_features.py` | 4 | HOG, LBP, histogram HSV, Canny, Harris, SIFT |
| `src/b5_classic.py` | 5 | baseline, ablation, LogReg/NB/k-NN/SVM/RF, GridSearch, PCA, K-means, phân tích lỗi |
| `src/b6_cnn.py` | 6 | CNN (FC, GAP), MLP, bảng đánh đổi |
| `src/b6_openset.py` | 6 | CNN 16 lớp (15 + "khác") |
| `src/detect.py` | — | pipeline phát hiện end-to-end (Ngày 6) |
| `src/prep_street.py` | — | duyệt / scale / đổi tên ảnh đường phố |
| `src/make_report.py` | — | sinh `report/report.md` + `report/qa.md` (Ngày 7) |
| `src/evaluate.py` | — | metric, confusion matrix, ghi bảng |
| `tests/test_day*.py`, `tests/test_street.py` | — | pytest cho từng ngày |

## Đầu ra Ngày 1
- `data/subset/X.npy, y.npy, groups.npy, split.npz, meta.csv, classes.csv`
- `results/figures/`: `fig_class_dist.png`, `fig_color_masks.png`, `fig_color_spaces.png`, `fig_preprocess.png`, `fig_cm_baseline.png`
- `results/tables/`: `class_dist.csv`, `mask_ratio.csv`, `brightness_std.csv`, `baseline.csv`

## Ngày 2 — Lọc không gian, miền tần số, hình thái học
```powershell
.\run_day2.ps1
```
| Hàm (`src/b3_preprocess.py`) | Ghi chú |
|---|---|
| `my_conv2d(img, k, mode)` | `'corr'` == `cv2.filter2D` (tương quan); `'conv'` xoay kernel 180° == `scipy.ndimage.convolve` |
| `add_gaussian_noise`, `add_salt_pepper`, `DENOISERS` | mean, Gaussian, median, bilateral |
| `freq_filter(gray, kind, d0)` | `ideal_lp/ideal_hp/gauss_lp/gauss_hp`; fftshift → mặt nạ → ifftshift → ifft2 |
| `otsu_threshold`, `clean_mask(mask, op)` | Otsu tự cài (khớp OpenCV); `erode/open/open+close` |
| `preprocess(img, cfg)` | cờ `denoise`, `gamma_exponent`, `auto_gamma`, `contrast` — thứ tự: khử nhiễu → gamma → tương phản |

Đầu ra: `results/tables/` `conv_check.csv`, `denoise.csv`, `denoise_best.csv`, `ringing.csv`, `morph.csv`, `ablation.csv`;
`results/figures/` `fig_denoise.png`, `fig_dft.png`, `fig_ringing.png`, `fig_morph.png`.

## Ngày 3 — Trích đặc trưng
```powershell
.\run_day3.ps1
```
| Hàm (`src/b4_features.py`) | Số chiều (ảnh 48×48) |
|---|---|
| `feat_hog` — 9 hướng, ô 8×8, block 2×2, L2-Hys | 900 |
| `feat_lbp` — P=8, R=1, **`nri_uniform`**, lưới 3×3, mỗi ô chuẩn hóa | 531 (`'uniform'` chỉ cho 90) |
| `feat_hsv` — 32 bin/kênh, H trên [0,180) | 96 |
| `load_features(name)` — cache `data/features/*.npy`; `'all'` = ghép | 1527 |
| `harris_response(variant='harris'|'noble')`, `shape_corners`, `poly_vertices` | đếm góc theo hình dạng |
| `sift_match(template, scene)` — ratio test 0.75 + RANSAC | |

Đầu ra: `feature_dims.csv`, `feature_knn.csv`, `corners_synthetic.csv`, `corners_by_shape.csv`, `sift_keypoints.csv`, `sift_match.csv`;
`fig_hog.png`, `fig_lbp.png`, `fig_corners.png`, `fig_sift.png`.

## Ngày 4 — Học máy cổ điển
```powershell
.\run_day4.ps1
```
- Chia dữ liệu: `b1_data.make_splits()` → `data/subset/splits.json` — train / val / test **theo track**,
  test giữ nguyên như Ngày 1. Ngày 4 và 5 đều nạp bằng `load_splits()`.
- Mọi mô hình: `pipe(clf)` = `make_pipeline(StandardScaler(), clf)` → scaler chỉ fit trên train.
- Chọn cấu hình tốt nhất theo **val macro F1**, báo cáo trên test.

Đầu ra: `results.csv` (5 bộ phân loại × 4 tổ hợp đặc trưng + đối chứng), `gridsearch_svm.csv`, `pca_speed.csv`,
`kmeans.csv`, `confused_pairs.csv`; `fig_pca.png`, `fig_kmeans.png`, `fig_cm.png`, `fig_errors.png`;
model `data/models/svm_best.joblib`.

## Ngày 5 — Mạng nơ-ron và CNN
```powershell
.\run_day5.ps1
```
- `SignNet(head='fc')` 1.323.823 tham số; `SignNet(head='gap')` 141.999 tham số (bảng `cnn_params.csv`).
- Augmentation chỉ cho train (xoay ±15°, dịch 10%, sáng/tương phản), **không lật ngang**; chuẩn hóa bằng mean/std của train.
- Adam, tối đa 25 epoch, early stopping theo val loss (patience 5).

Đầu ra: thêm `cnn_fc`, `cnn_gap`, `mlp256__hog` vào `results.csv`; `cnn_params.csv`, `curves_cnn_*.csv`, `tradeoff.csv`;
`fig_augment.png`, `fig_curves.png`, `fig_cm_cnn.png`; model `data/models/cnn_best.pt`, `cnn_fc_best.pt`, `cnn_gap_best.pt`.

## Ngày 6 — Pipeline end-to-end (`src/detect.py`)
```powershell
.\run_day6.ps1
.\.venv\Scripts\python src\detect.py --image duong\dan\anh.jpg     # chạy 1 ảnh bất kỳ
```
Ảnh → mask HSV đỏ/xanh (cân bằng kênh V, nới S/V) → opening + closing → nối mảnh viền (dilate 3×3 ×2)
→ vùng liên thông lọc theo diện tích / tỉ lệ cạnh / extent ∈ [0.40, 0.90] (loại cột sơn đỏ-trắng)
→ cắt vuông (pad −10%) → CNN → ngưỡng softmax 0.9 → NMS (IoU 0.3).

- Mọi tham số của bước tìm ứng viên được **chọn trên ảnh GTSRB gốc của tập val** (`detect_tuning_val.csv`), báo cáo trên test.
- Đánh giá 1: ảnh GTSRB **gốc** tập test, ROI trong file GT là hộp chuẩn → recall ứng viên (IoU ≥ 0.5), độ chính xác end-to-end.
- Đánh giá 2: ảnh đường phố ở mức ảnh (TP/FP/FN theo tập lớp), gồm cả ảnh chỉ có biển ngoài 15 lớp để đo báo động nhầm.
- `src/b6_openset.py`: CNN 16 lớp = 15 lớp + lớp **"khác"** (28 lớp GTSRB còn lại, chia theo track) để từ chối biển ngoài tập.

Đầu ra: `detect_tuning_val.csv`, `detect_gtsrb.csv`, `detect_gtsrb_per_image.csv`, `detect_street.csv`, `detect_threshold.csv`,
`detect_ablation.csv`, `openset.csv`, `openset_per_class.csv`; `fig_detect_pipeline.png`, `fig_detect_street.png`,
`results/figures/detect/*.jpg`; model `data/models/cnn_fc_open16_best.pt`.

## Ngày 7 — Báo cáo và chuẩn bị bảo vệ
```powershell
.\run_day7.ps1
```
`src/make_report.py` sinh `report/report.md` (báo cáo, hình nhúng từ `results/figures/`) và `report/qa.md`
(câu hỏi bảo vệ + đáp án); `src/make_docx.py` chuyển cả hai sang Word: `report/report.docx`, `report/qa.docx`. Mọi con số đọc từ `results/tables/*.csv` — muốn đổi số thì chạy lại ngày tương ứng rồi chạy lại script này.
