# Chạy lại toàn bộ phần VIDEO. Mô hình đã có sẵn trong data\models nên bỏ qua bước huấn luyện (thêm -Train để làm lại).
param([switch]$Train)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
function Step($argsList) { & $py @argsList; if ($LASTEXITCODE -ne 0) { throw "Lỗi ở bước: $argsList" } }

Step @("src/refine_labels.py")
if ($Train) {
    Step @("src/b6_video.py", "--mine")
    Step @("src/b6_video.py", "--epochs", "20")
    Step @("src/tune_video.py")
}
$vids = @("data/videos/video_01.mp4", "data/videos/video_02.mp4", "data/videos/video_03.mp4")
Step (@("src/video.py", "--config", "config/baseline.json", "--output", "outputs/baseline", "--no-video", "--input") + $vids)
Step (@("src/video.py", "--config", "config/thu_lan1.json", "--output", "outputs/thu_lan1", "--no-video", "--input") + $vids)
Step (@("src/video.py", "--config", "config/thu_lan2.json", "--output", "outputs/thu_lan2", "--no-video", "--input") + $vids)
Step (@("src/video.py", "--input") + $vids)
foreach ($d in "outputs/baseline", "outputs/thu_lan1", "outputs/thu_lan2", "outputs") {
    Step @("src/video_eval.py", "--pred", $d, "--videos", "video_01", "video_02", "video_03")
}
Step @("src/bench_fps.py", "--frames", "150")
Step @("src/make_bao_cao.py")
