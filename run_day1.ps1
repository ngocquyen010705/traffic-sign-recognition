# Chạy lại toàn bộ Ngày 1 từ đầu (sinh mọi con số / hình vào results/)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot            # luôn chạy từ thư mục tsr-project, gọi từ đâu cũng được
$env:PYTHONIOENCODING = "utf-8"       # in tiếng Việt không lỗi font trong console
$py = ".\.venv\Scripts\python.exe"
& $py src\b1_data.py
& $py src\b2_color.py
& $py src\b3_preprocess.py --day 1
& $py src\b5_classic.py --baseline
& $py -m pytest -q tests
