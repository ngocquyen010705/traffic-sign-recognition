# Ngày 7: sinh báo cáo + câu hỏi bảo vệ từ results/tables (cần kết quả Ngày 1–6)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
& $py src\make_report.py               # report\report.md, report\qa.md
& $py src\make_docx.py                 # report\report.docx, report\qa.docx (Word)
& $py -m pytest -q tests
