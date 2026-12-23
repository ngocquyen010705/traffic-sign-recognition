# Chạy lại toàn bộ Ngày 3 (cần data/subset từ Ngày 1)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\b4_features.py               # feature_dims, feature_knn, corners, sift + 4 hình; cache data\features
& $py -m pytest -q tests
