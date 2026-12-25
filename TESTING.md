# Hướng dẫn kiểm thử (test) dự án TSR

Tài liệu này hướng dẫn chạy test, đọc kết quả, biết mỗi test kiểm tra điều gì và phải làm gì khi một test báo lỗi.
Dự án hiện có **136 test** (pytest) trong thư mục `tests/`. Toàn bộ chạy trong khoảng 30 giây.

> Mọi lệnh dưới đây chạy trong **PowerShell**, đứng ở thư mục `tsr-project`:
> ```powershell
> cd D:\TGMGT\PROJECT_TGMT\tsr-project
> ```
> Lệnh gọi Python luôn bắt đầu bằng `.\` (ví dụ `.\.venv\Scripts\python`). Thiếu `.\` hoặc đứng sai thư mục là hai lỗi hay gặp nhất.

---

## 1. Chạy toàn bộ test

```powershell
.\.venv\Scripts\python -m pytest -q tests
```

Kết quả mong đợi (dòng cuối):

```
136 passed in 11.86s
```

| Dòng cuối hiện | Nghĩa là | Làm gì |
|---|---|---|
| `136 passed` | Mọi thứ đúng | Không cần làm gì |
| `… passed, 5 skipped` | Một số test **bỏ qua** vì thiếu dữ liệu/kết quả (thường gặp trên máy mới) | Chạy lại các script `run_dayN.ps1` còn thiếu kết quả (mục 6) |
| `1 failed, 135 passed` | Có test **hỏng** | Đọc mục 4 để biết test đó kiểm tra gì, rồi mục 7 |
| `ModuleNotFoundError` / `No module named …` | Chưa có môi trường Python | Xem `README.md` mục Cài đặt (tạo `.venv`, cài `requirements.txt`) |

Muốn xem tên từng test và kết quả: thêm `-v`

```powershell
.\.venv\Scripts\python -m pytest -v tests
```

---

## 2. Chạy một phần

| Muốn | Lệnh |
|---|---|
| Chỉ test của một ngày | `.\.venv\Scripts\python -m pytest -q tests\test_day3.py` |
| Chỉ một test | `.\.venv\Scripts\python -m pytest -q tests\test_day1.py::test_red_mask_needs_two_ranges` |
| Các test có tên chứa một từ | `.\.venv\Scripts\python -m pytest -q tests -k gamma` |
| Dừng ngay ở test hỏng đầu tiên | `.\.venv\Scripts\python -m pytest -q tests -x` |
| Chỉ chạy lại các test vừa hỏng | `.\.venv\Scripts\python -m pytest -q tests --lf` |
| Xem chi tiết lỗi đầy đủ | `.\.venv\Scripts\python -m pytest tests -x --tb=long` |
| Xem test nào chạy chậm nhất | `.\.venv\Scripts\python -m pytest -q tests --durations=5` |
| Liệt kê test mà không chạy | `.\.venv\Scripts\python -m pytest --collect-only -q tests` |

---

## 3. Hai loại test

1. **Test đơn vị** — dùng ảnh/ma trận **tự tạo** trong code (ô màu đỏ 8×8, hình tam giác vẽ sẵn, ảnh ngẫu nhiên…).
   Không cần dữ liệu GTSRB, chạy được ngay sau khi cài môi trường. Chúng kiểm tra **công thức và các bẫy** của từng bài học.
2. **Test dữ liệu & kết quả** — đọc `data/subset/`, `data/features/`, `data/models/`, `results/tables/*.csv`.
   Nếu các file đó chưa có, test được đánh dấu **skipped** (bỏ qua, không phải lỗi) kèm lý do, ví dụ
   `chưa chạy src/b1_data.py`. Chúng kiểm tra **kết quả thực nghiệm** có hợp lý và không bị rò rỉ dữ liệu.

Xem lý do bỏ qua: `.\.venv\Scripts\python -m pytest -q tests -rs`

---

## 4. Mỗi file test kiểm tra gì

### `tests/test_day1.py` — Dữ liệu, không gian màu, xử lý điểm ảnh (18 test)
| Test | Kiểm tra | Khi đỏ, nghi ngờ |
|---|---|---|
| `test_read_rgb_returns_rgb`, `test_write_read_roundtrip` | Đọc ảnh ra **RGB** (không phải BGR), đường dẫn tiếng Việt/dấu cách vẫn đọc được | `b1_data.read_rgb` / `write_rgb` |
| `test_opencv_hue_is_half_degree` | Hue OpenCV ∈ [0,179] (= độ/2) | phiên bản OpenCV |
| `test_red_mask_needs_two_ranges` | Mask đỏ phải OR **hai** khoảng Hue; một khoảng bỏ sót đỏ ở cuối vòng | `b2_color.red_mask` |
| `test_blue_mask_and_exclusions`, `test_bgr2hsv_on_rgb_is_wrong` | Mask xanh đúng; dùng nhầm `COLOR_BGR2HSV` trên ảnh RGB biến đỏ thành xanh | `b2_color` |
| `test_color_roundtrips`, `test_geometry_identity_and_flip` | Chuyển màu đi rồi về, biến đổi hình học | `b2_color` |
| `test_gamma_convention`, `test_float_before_divide`, `test_auto_gamma_hits_target` | Quy ước gamma `g = f**gamma_exponent` (64 → 16 với số mũ 2), đổi float trước khi chia | `b3_preprocess.gamma_correct` |
| `test_equalize_on_luma_keeps_color_per_channel_does_not`, `test_clahe_and_normalize_shapes_and_effect` | Cân bằng trên kênh L/V giữ màu; từng kênh R,G,B làm lệch màu | `b3_preprocess` |
| `test_subset_arrays_and_load_time` *(cần dữ liệu)* | 7.210 ảnh 48×48, 15 lớp, nạp < 1 giây | chạy lại `run_day1.ps1` |
| `test_split_has_no_track_leak` *(cần dữ liệu)* | Train và test **không chung track** | `b1_data.track_split` |
| `test_subset_is_rgb_…`, `test_mask_ratio_by_group`, `test_result_tables_exist` *(cần kết quả)* | Dữ liệu thật đúng RGB; biển xanh nhiều pixel xanh; đủ bảng/hình Ngày 1 | `run_day1.ps1` |

### `tests/test_day2.py` — Lọc, miền tần số, hình thái học (18 hàm, chạy nhiều tham số)
| Test | Kiểm tra |
|---|---|
| `test_corr_matches_filter2D`, `test_conv_matches_true_convolution`, `test_filter2D_is_correlation_not_convolution`, `test_sobel_sign_on_ramp` | `my_conv2d` tự cài khớp OpenCV/SciPy; `cv2.filter2D` là **tương quan**; với Sobel tích chập = −tương quan |
| `test_border_is_reflect101`, `test_color_and_bad_kernel`, `test_symmetric_kernel_conv_equals_corr` | Xử lý biên, ảnh màu, kernel sai kích thước |
| `test_noise_generators`, `test_median_beats_gaussian_on_salt_pepper` | Sinh nhiễu đúng tỉ lệ; median thắng Gauss với muối tiêu |
| `test_dft_lowpass_identity_and_dc`, `test_mask_centered_after_shift`, `test_bug_forgot_*`, `test_gibbs_ringing` | DFT: LP + HP = ảnh; quên `ifftshift` ra **bàn cờ**; quên `fftshift` mất DC; lọc lý tưởng vọt lố ~9% |
| `test_otsu_matches_opencv`, `test_opening_removes_specks_keeps_object_erosion_shrinks` | Otsu tự cài khớp OpenCV; opening xóa đốm mà giữ vật thể, erosion làm teo |
| `test_preprocess_flags` | `preprocess(img, cfg)` bật/tắt đúng từng bước, khóa sai báo lỗi |
| `test_day2_tables` *(cần kết quả)* | Bảng PSNR/SSIM, ablation, hình Ngày 2 đầy đủ và hợp lý |

### `tests/test_day3.py` — Đặc trưng (15 hàm)
| Test | Kiểm tra |
|---|---|
| `test_hog_dim_formula_matches_skimage`, `test_dims_table_all_match` | Số chiều tính tay = code: HOG 900, 3780, 324; tổng 1.527 |
| `test_lbp_uniform_trap`, `test_lbp_cells_normalized`, `test_lbp_flat_image_border_effect` | `uniform` chỉ 10 mã, `nri_uniform` 59; mỗi ô chuẩn hóa tổng = 1; hiệu ứng viền |
| `test_hsv_hist` | Histogram HSV 96 chiều, Hue trên thang 180 |
| `test_harris_matches_opencv_squared_trace`, `test_noble_formula`, `test_sobel_gx_highlights_vertical_edge` | Harris = det − κ·trace² (có bình phương); công thức Noble; Gx làm nổi biên dọc |
| `test_shape_corners_absolute_threshold`, `test_relative_threshold_trap_on_circle`, `test_poly_vertices_synthetic` | Đếm góc: tam giác 3, vuông 4, tròn 0; ngưỡng 0,01·R.max sai trên hình tròn |
| `test_sift_matches_rotated_copy` | SIFT khớp được bản sao xoay |
| `test_cached_features_shapes`, `test_day3_tables` *(cần kết quả)* | Đặc trưng lưu sẵn đúng kích thước; HOG > LBP > LBP uniform |

### `tests/test_day45.py` — Học máy cổ điển và CNN (10 hàm)
| Test | Kiểm tra |
|---|---|
| `test_splits_by_track_no_leak_and_same_test_as_day1` *(cần dữ liệu)* | train/val/test không chung track; test **giống hệt** Ngày 1 |
| `test_scaler_fit_only_on_train` | `StandardScaler` trong pipeline chỉ học từ train |
| `test_cnn_param_count_by_hand`, `test_doc_table_misses_batchnorm`, `test_cnn_shapes` | Tham số tính tay = PyTorch (1.323.823 / 141.999); bảng tài liệu thiếu 640 tham số BatchNorm |
| `test_augmentation_has_no_flip_and_only_on_train`, `test_mean_std_from_train_only`, `test_predict_uses_eval_mode` | Không lật ngang; augmentation chỉ cho train; chuẩn hóa theo train; đánh giá ở `eval()` |
| `test_day4_results_table`, `test_day5_results` *(cần kết quả)* | Đủ 20 dòng bảng chính, đối chứng scaler, GridSearch, K-means, CNN, bảng đánh đổi |

### `tests/test_day6.py` — Pipeline phát hiện (10 hàm)
| Test | Kiểm tra |
|---|---|
| `test_iou_and_nms`, `test_square_crop`, `test_image_level_and_consistency` | IoU, NMS, cắt vùng, cách đếm TP/FP/FN |
| `test_candidates_synthetic_scene`, `test_extent_values`, `test_join_reconnects_broken_ring`, `test_color_masks_day1_equals_b2` | Trên cảnh vẽ sẵn: tìm đúng vòng đỏ, đĩa xanh, tam giác; **loại cột sơn đỏ-trắng**; nối được viền bị đứt |
| `test_other_class_is_rejected_and_conf_threshold` | Lớp "khác" bị từ chối; dưới ngưỡng 0,9 bị bỏ |
| `test_day6_tables`, `test_openset_table` *(cần kết quả)* | Bảng đánh giá GTSRB gốc, bảng chỉnh trên val, CNN tập mở |

### `tests/test_day7.py` — Báo cáo và slide (5 test)
| Test | Kiểm tra |
|---|---|
| `test_pct_format` | Định dạng số kiểu Việt (98,9%; 1.323.823) |
| `test_report_numbers_come_from_csv` | Số trong báo cáo đúng bằng số trong CSV; đủ ≥ 30 câu hỏi bảo vệ |
| `test_report_figures_exist` | Mọi hình nhúng trong báo cáo đều tồn tại |
| `test_docx_export` | File Word đủ hình, đủ bảng, không còn ký hiệu Markdown sót lại |
| `test_slide_numbers_exist_in_generated_report` | Mọi con số % gõ tay trong slide (`report/slides/`) có trong báo cáo sinh từ CSV |

### `tests/test_street.py` — Script ảnh đường phố (7 test)
Chạy trên **thư mục tạm**, không đụng `data/street/` thật: thu nhỏ giữ tỉ lệ và **không phóng to**; đọc cột `sign_ids`
(`2`, `14;17`, `2;x`, `x`); lần chạy đầu chỉ đăng ký ảnh; ảnh hợp lệ đổi tên `street_NN.jpg` và chuyển ảnh gốc sang
`original/`; ảnh lỗi giữ nguyên chỗ; chạy lại không đổi gì; `--dry-run` không ghi file.

### `tests/test_video.py` — Phần video (32 test)
| Nhóm | Kiểm tra |
|---|---|
| Cấu hình | khóa sai tên, ROI sai báo lỗi; `min_hits`/`max_age` đổi theo FPS của video |
| Theo dõi | một biển di chuyển giữ nguyên ID; chỉ công bố sau `min_hits` khung; bỏ phiếu lớp; lớp “khác” không được công bố; biển mất dấu ngắn giữ ID, mất dấu lâu tính là biển mới |
| Mô hình | trung bình xác suất nhiều mạng 16 lớp; ảnh bảng hiệu tự vẽ đúng kích thước, đúng nhãn |
| Đánh giá | đếm đúng TP/FP/FN, track trùng tính là báo nhầm; file nhãn nhất quán |
| Đầu ra | video thiếu/hỏng báo lỗi rõ ràng; chạy trọn trên video tự tạo ra đủ MP4, CSV, JSON |

---

## 5. Kiểm tra từng ngày từ đầu đến cuối (end-to-end)

Mỗi script chạy lại toàn bộ thí nghiệm của ngày đó **rồi tự chạy pytest** ở cuối:

| Script | Thời gian (CPU) | Sinh ra |
|---|---|---|
| `powershell -ExecutionPolicy Bypass -File run_day1.ps1` | ~3 phút lần đầu, ~10 s các lần sau | `data/subset/`, bảng & hình Ngày 1 |
| `run_day2.ps1` | ~15 s | bảng khử nhiễu, DFT, morphology, ablation |
| `run_day3.ps1` | ~30 s | `data/features/`, bảng đặc trưng, góc, SIFT |
| `run_day4.ps1` | ~10 phút | `results.csv`, GridSearch, PCA, K-means, `svm_best.joblib` |
| `run_day5.ps1` | ~12 phút | 2 CNN + MLP, bảng đánh đổi |
| `run_day6.ps1` | ~15 phút | đánh giá phát hiện, CNN tập mở |
| `run_day7.ps1` | ~10 s | `report/*.md`, `report/*.docx`, snapshot |

**Kiểm tra tái lập:** chạy lại một ngày, các con số trong `results/tables/*.csv` phải **giữ nguyên** (seed 42).
Riêng thời gian chạy và CNN có thể lệch nhẹ nếu khác máy/số luồng CPU.
So nhanh bằng cách đối chiếu các file trong `results/tables/` với bản cũ.

---

## 6. Trên máy mới

```powershell
.\.venv\Scripts\python -m pytest -q tests -rs   # liệt kê test bị bỏ qua và lý do
```
Chạy các script `run_day1.ps1` … `run_day7.ps1` theo thứ tự để sinh dữ liệu còn thiếu.
Xong, chạy lại mục 1: phải ra `136 passed` (không còn `skipped`).

---

## 7. Khi một test báo lỗi (failed)

1. Đọc dòng `E   …` ngay dưới tên test: pytest in giá trị thật và giá trị mong đợi.
2. Tra bảng ở mục 4 xem test đó canh giữ điều gì và file nguồn liên quan.
3. Phân biệt:
   - **Test đơn vị đỏ** → code bị sửa sai (vd. ai đó đổi `COLOR_RGB2HSV` thành `COLOR_BGR2HSV`). Sửa code, **không sửa test cho xanh**.
   - **Test kết quả đỏ** → kết quả cũ/thiếu. Chạy lại `run_dayN.ps1` của ngày tương ứng.
   - `test_slide_numbers_exist_in_generated_report` đỏ → số trong slide đã lỗi thời so với CSV; sửa slide ghi trong thông báo lỗi.
4. Chỉ sửa test khi test **sai về mặt sự thật** (đã có ví dụ: hộp chuẩn của vòng tròn tính thiếu độ dày nét vẽ) và ghi rõ lý do trong docstring của test.

**Lỗi thường gặp không phải do test:**
| Thông báo | Nguyên nhân | Cách sửa |
|---|---|---|
| `The module '.venv' could not be loaded` | Gõ `.venv\Scripts\python` thiếu `.\` | Gõ `.\.venv\Scripts\python` |
| `file or directory not found: tests` | Đứng sai thư mục | `cd D:\TGMGT\PROJECT_TGMT\tsr-project` |
| Chữ tiếng Việt in ra bị lỗi | Console Windows không dùng UTF-8 | `$env:PYTHONIOENCODING="utf-8"` (các `run_dayN.ps1` đã tự đặt) |
| `.venv` copy từ máy khác không chạy | venv gắn đường dẫn máy cũ | Xóa `.venv`, tạo lại theo `README.md` |

---

## 8. Kiểm tra bằng mắt (không tự động được)

| Kiểm tra | Ở đâu | Đạt khi |
|---|---|---|
| 15 lớp đúng biển | `results/figures/fig_class_samples.png` | Mỗi hàng đúng loại biển ghi bên trái |
| Mask màu | `fig_color_masks.png`, `fig_morph.png` | Viền đỏ/biển xanh hiện trắng, nền đen |
| Ảnh phát hiện | `results/figures/detect/*.jpg`, `fig_detect_street.png` | Hộp xanh nằm đúng biển |
| Báo cáo Word | `report/report.docx` (mở bằng Word, chọn **Yes** khi hỏi cập nhật trường) | Có mục lục, hình không tách khỏi chú thích, không trang trắng |
| Slide | `report/slides/project/` | Không chữ tràn, bìa đã điền tên/MSSV/GVHD |
| Nhãn ảnh đường phố | `data/street/labels.csv` | Cột `sign_ids` đúng với biển trong ảnh |

---

## 9. Viết thêm test

- Đặt trong `tests/test_dayN.py` của ngày tương ứng, tên hàm bắt đầu bằng `test_`, docstring tiếng Việt nói rõ đang canh bẫy gì.
- Ưu tiên dữ liệu **tự tạo** (nhỏ, chạy nhanh, không cần GTSRB). Test cần dữ liệu thật thì gắn
  `@pytest.mark.skipif(not (b1.SUBSET_DIR / "X.npy").exists(), reason="…")` để máy mới không báo đỏ oan.
- Test ghi file thì dùng thư mục tạm `tmp_path` của pytest, không ghi vào `data/` hay `results/`.
- Chạy lại toàn bộ (mục 1) trước khi kết thúc phiên làm việc.
