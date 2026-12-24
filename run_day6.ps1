# Chạy lại toàn bộ Ngày 6 (cần model Ngày 5, splits.json, data/street/labels.csv)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\detect.py --tune          # detect_tuning_val.csv: chọn tham số trên ẢNH GỐC TẬP VAL
& $py src\b6_openset.py             # CNN 16 lớp (15 + 'khác'): openset.csv
& $py src\detect.py                 # GTSRB gốc (test) + ảnh đường phố + so sánh cấu hình + hình
& $py -m pytest -q tests
