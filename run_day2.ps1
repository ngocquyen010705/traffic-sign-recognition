# Chạy lại toàn bộ Ngày 2 (cần data/subset từ Ngày 1)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\b3_preprocess.py --day 2     # conv_check, denoise, ringing, morph + 5 hình
& $py src\b5_classic.py --ablation     # ablation.csv
& $py -m pytest -q tests
