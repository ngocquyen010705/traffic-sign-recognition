"""Test Ngày 7: báo cáo sinh từ CSV, không có số bịa, hình được nhúng đều tồn tại."""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import make_report as mr  # noqa: E402

need = pytest.mark.skipif(not (ROOT / "results" / "tables" / "detect_ablation.csv").exists(),
                          reason="cần kết quả Ngày 1–6")


def test_pct_format():
    assert mr.pct(0.98889) == "98,9%" and mr.pct(0.5768, 2) == "57,68%"
    assert mr.intv(1323823) == "1.323.823"


@need
def test_report_numbers_come_from_csv():
    F = mr.Facts()
    rep, qa = mr.build_report(F), mr.build_qa(F)
    res = pd.read_csv(ROOT / "results" / "tables" / "results.csv").set_index("experiment")
    for exp in ("cnn_fc", "cnn_gap", "svm_rbf__hog"):
        assert mr.pct(res.loc[exp, "accuracy"]) in rep
    base = pd.read_csv(ROOT / "results" / "tables" / "baseline.csv").set_index("experiment")
    assert mr.pct(base.loc["baseline_gray2304_knn3", "accuracy"]) in rep
    assert "nan" not in rep.lower().replace("nanh", "") and "{" not in qa
    assert qa.count("**") >= 2 * 30                                  # ≥ 30 câu hỏi


@need
def test_report_figures_exist():
    rep = mr.build_report(mr.Facts())
    figs = re.findall(r"\]\(\.\./results/figures/([^)]+)\)", rep)
    assert len(figs) >= 20
    for f in figs:
        assert (ROOT / "results" / "figures" / f).exists(), f


@need
def test_docx_export(tmp_path):
    import make_docx as mdx
    from docx import Document
    md = tmp_path / "r.md"
    md.write_text(mr.build_report(mr.Facts()).replace("../results/figures", str(ROOT / "results" / "figures")),
                  encoding="utf-8")
    st = mdx.convert(md, tmp_path / "r.docx", toc=True)
    assert st["images"] >= 20 and not st["missing_images"] and st["tables"] >= 20
    d = Document(tmp_path / "r.docx")
    assert len(d.inline_shapes) == st["images"] and len(d.tables) == st["tables"]
    text = "\n".join(p.text for p in d.paragraphs)
    assert "**" not in text and "$" not in text                     # markdown đã được chuyển hết
    assert mdx.latex_to_text(r"\det S - \kappa\,(\operatorname{trace} S)^2") == "det S - κ (trace S)^2"


SLIDES = ROOT / "report" / "slides" / "project" / "slides"


@need
@pytest.mark.skipif(not SLIDES.exists(), reason="chưa có slide")
def test_slide_numbers_exist_in_generated_report():
    """Số trong slide được gõ tay -> mọi số dạng 'xx,x%' phải có trong report.md (sinh từ CSV)."""
    rep = mr.build_report(mr.Facts()) + mr.build_qa(mr.Facts())
    # chấp nhận cả số báo cáo in 2 chữ số thập phân (58,53% -> 58,5%)
    rep += " ".join(mr.pct(float(a.replace(",", ".")) / 100) for a in re.findall(r"(\d{1,2},\d{2})%", rep))
    missing = []
    for f in sorted(SLIDES.glob("*.html")):
        body = re.sub(r"<aside>.*?</aside>", "", f.read_text(encoding="utf-8"), flags=re.S)
        for n in set(re.findall(r"\b\d{1,2},\d%", body)):
            if n not in rep:
                missing.append(f"{f.name}: {n}")
    assert not missing, missing
