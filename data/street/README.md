# Ảnh đường phố thật (dành cho Ngày 6)

Cần 8–12 ảnh **có biển thuộc 15 lớp**, ưu tiên ảnh gốc chụp bằng điện thoại.

```powershell
.\.venv\Scripts\python src\prep_street.py --classes   # xem id 15 lớp
.\.venv\Scripts\python src\prep_street.py            # lần 1: đăng ký ảnh mới vào labels.csv
# mở labels.csv, điền cột sign_ids (vd: 2 | 14;17 | 2;x | x)
.\.venv\Scripts\python src\prep_street.py            # lần 2: duyệt -> street_NN.jpg, gốc vào original/
```

- Hợp lệ: thu nhỏ để cạnh dài ≤ 1024 px, đổi tên `street_NN.jpg`, ảnh gốc chuyển sang `original/`.
- Không hợp lệ: giữ nguyên chỗ cũ, ghi lý do vào `labels.csv`; sửa nhãn rồi chạy lại.
- `--dry-run` để chỉ kiểm tra, không đổi file nào.
