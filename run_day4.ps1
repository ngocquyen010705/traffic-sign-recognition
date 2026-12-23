# Chạy lại toàn bộ Ngày 4 (cần data/subset từ Ngày 1 và data/features từ Ngày 3)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\b5_classic.py --day4     # results.csv (20+ dòng), gridsearch, PCA, K-means, CM, ca sai
& $py -m pytest -q tests
