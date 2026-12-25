# Câu hỏi bảo vệ dự kiến và đáp án

> Sinh tự động bởi `src/make_report.py` lúc 2026-12-22 20:53; số liệu đọc từ `results/tables/`. Chi tiết và nguồn: `report/report.md`.


## Dữ liệu & đánh giá

**1. Vì sao không chia train/test ngẫu nhiên?**  
Mỗi track là ~30 khung của cùng một tấm biển; chia ngẫu nhiên đặt ảnh gần như trùng nhau ở cả hai phía. Cùng baseline: ngẫu nhiên 83,2%, theo track 57,7%.

**2. Vì sao không dùng GroupShuffleSplit như tài liệu?**  
Lớp Tốc độ 20 chỉ có 7 track; chia toàn cục có thể để lớp này không có ảnh nào trong test. Đồ án chia theo track trong từng lớp.

**3. Vì sao báo cáo macro F1 chứ không phải micro?**  
Micro F1 với phân loại một nhãn bằng accuracy, bị lớp đông chi phối; macro F1 cho mỗi lớp trọng số như nhau nên lớp Tốc độ 20 (210 ảnh) không bị che.

**4. Chọn cấu hình tốt nhất dựa vào đâu?**  
Dựa vào macro F1 trên tập val (tách theo track từ train). Test chỉ dùng để báo cáo, chưa từng dùng để chọn.

**5. Vì sao chọn 15 lớp này?**  
Có chủ đích: 5 biển tốc độ dễ lẫn (nơi phân tích lỗi), 4 tam giác, 3 xanh, 3 hình đặc biệt — đủ đa dạng màu và hình dạng.


## Màu & điểm ảnh (Bài 1–2)

**6. Vì sao mask đỏ phải lấy hai khoảng Hue?**  
Đỏ nằm ở hai đầu vòng Hue (0° và 360°). Một khoảng mất 11%–34% pixel đỏ.

**7. H trong OpenCV có miền giá trị nào?**  
[0,179] — bằng độ chia 2, để vừa một byte.

**8. Gamma γ > 1 làm sáng hay tối?**  
Tùy quy ước: g = f^γ thì γ > 1 làm tối; g = f^(1/γ) thì γ > 1 làm sáng. Repo dùng g = f^gamma_exponent.

**9. Vì sao không equalize từng kênh R, G, B?**  
Mỗi kênh bị kéo giãn khác nhau nên tỉ lệ R:G:B thay đổi → lệch màu. Phải làm trên kênh L hoặc V.

**10. Vì sao CLAHE giúp ít hơn equalize trong ablation?**  
CLAHE là cục bộ, tăng tương phản trong từng ô chứ không đưa độ sáng các ảnh về cùng mức (chỉ giảm 15% độ lệch sáng).


## Lọc & hình thái học (Bài 3)

**11. cv2.filter2D là tích chập hay tương quan?**  
Tương quan (không xoay kernel). Với Sobel, tích chập đúng định nghĩa cho kết quả đổi dấu.

**12. Bộ lọc nào cho nhiễu muối tiêu?**  
Median: 36,2, 35,1, 33,0 dB ở 2/5/10%. Median lấy trung vị nên bỏ hẳn giá trị cực trị; Gauss chỉ làm loang nó ra.

**13. Lọc thông thấp lý tưởng gây ra hiện tượng gì?**  
Gợn sóng (Gibbs) quanh cạnh: vọt lố ~9%. Lý do: cắt cứng trong miền tần số tương ứng tích chập với hàm sinc ở miền không gian.

**14. Vì sao phải fftshift?**  
Để thành phần tần số 0 về tâm, khớp với mặt nạ tròn ở tâm; trước khi biến đổi ngược phải ifftshift trả lại.

**15. Khử đốm nhỏ: erosion hay opening?**  
Opening. Cả hai xóa đốm nhưng erosion làm teo vật thể (còn 54%), opening giữ được 81%.


## Đặc trưng (Bài 4)

**16. Tính số chiều HOG cho ảnh 48×48?**  
6 ô mỗi chiều → 5 block mỗi chiều → 25 block × 4 ô × 9 hướng = 900.

**17. LBP uniform có bao nhiêu bin?**  
Bản không bất biến quay: 58 mẫu uniform + 1 = 59. scikit-image method='uniform' là bản bất biến quay, chỉ 10 bin — phải dùng 'nri_uniform'.

**18. Hai công thức Harris khác nhau thế nào?**  
Harris: det − κ·trace² (cần κ ∈ [0,04; 0,15]); Noble: det/(trace + ε) (không cần κ). OpenCV dùng bản Harris.

**19. Vì sao không dùng SIFT làm đặc trưng phân loại?**  
Số keypoint thay đổi theo ảnh (TB 21) nên không có vector độ dài cố định; và SIFT khớp cùng vật thể chứ không khớp cùng loại biển.

**20. Đặc trưng nào quan trọng nhất?**  
Hình dạng: HOG+SVM 94,5%, LBP+SVM 88,2%, màu+SVM 28,6%.


## Học máy cổ điển (Bài 5)

**21. Vì sao StandardScaler phải nằm trong pipeline?**  
Để mean/std chỉ học từ train; fit trên toàn bộ dữ liệu là để thông tin test rò vào huấn luyện.

**22. Vì sao Naive Bayes kém trên HOG?**  
Giả định các chiều độc lập, sai với HOG (các bin lân cận tương quan) → đếm trùng bằng chứng. 89,1% vs SVM 94,5%.

**23. SVM không chuẩn hóa có hỏng không?**  
Với đặc trưng đã chuẩn hóa sẵn thì không (94,9%); khi ghép khối khác thang đo thì có (29,9%).

**24. K-means dùng để làm gì trong đồ án?**  
Để cho thấy phân cụm không giám sát nhóm theo thứ đặc trưng mã hóa: ARI với lớp 0,06 trên màu, 0,52 trên HOG.

**25. Mô hình nhầm nhiều nhất ở đâu?**  
Giữa các biển tốc độ: Toc do 50 → Toc do 80 (14 ảnh) đứng đầu.


## CNN (Bài 6)

**26. Tầng nào chiếm nhiều tham số nhất?**  
fc1 (4608×256 + 256) ≈ 89% tổng 1.323.823. Thay bằng GAP còn 141.999.

**27. Vì sao không lật ngang khi augmentation?**  
Lật biển 'đi bên phải', 'rẽ phải' tạo ra biển khác nghĩa với nhãn cũ.

**28. Vì sao chuẩn hóa bằng mean/std của tập train?**  
Số ImageNet không đại diện cho ảnh biển báo; dùng test để tính là rò rỉ.

**29. Quên model.eval() thì sao?**  
BatchNorm dùng thống kê của batch và Dropout vẫn tắt nơ-ron → kết quả kém và không ổn định.

**30. CNN hơn SVM bao nhiêu và đánh đổi gì?**  
98,9% vs 94,5%; tốc độ suy luận tương đương, nhưng huấn luyện vài phút so với ~1 giây.


## Pipeline phát hiện

**31. Pipeline gồm những bước nào?**  
Mask màu → hình thái học + nối mảnh → vùng liên thông lọc theo hình học → CNN → ngưỡng xác suất → NMS.

**32. Khâu nào là điểm yếu?**  
Tìm vùng: CNN trên ROI chuẩn đúng 98,9%, end-to-end chỉ 82,0%.

**33. Vì sao không chỉnh tham số theo ảnh đường phố?**  
Đó là tập kiểm tra; chỉnh theo nó là học thuộc tập test. Tham số được chọn trên ảnh GTSRB gốc của tập val.

**34. Biển không thuộc 15 lớp thì sao?**  
CNN 15 lớp buộc phải chọn một lớp, thường với xác suất ≈ 1. Thử thêm lớp 'khác': từ chối 98,8% biển GTSRB lạ nhưng không tổng quát sang biển Việt Nam (domain shift).
