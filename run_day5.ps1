# Chạy lại toàn bộ Ngày 5 (cần splits.json và data/models/svm_best.joblib từ Ngày 4)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\b6_cnn.py                # 2 CNN + MLP, cnn_params.csv, tradeoff.csv, hình
& $py -m pytest -q tests
