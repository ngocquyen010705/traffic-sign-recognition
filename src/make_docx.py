"""Ngày 7 — Chuyển report/report.md và report/qa.md (do make_report.py sinh) sang Word .docx.

Chạy (từ tsr-project, SAU make_report.py):
    .\\.venv\\Scripts\\python src\\make_docx.py
Đầu ra: report/report.docx, report/qa.docx  (A4, Times New Roman 13, lề 2–3 cm, có mục lục tự động)

Bộ chuyển đổi chỉ hiểu đúng tập con Markdown mà make_report.py sinh ra: tiêu đề #..####, đoạn văn,
bảng |..|, ảnh ![..](..), danh sách '- ' / '1. ', trích dẫn '> ', khối ``` ```, **đậm**, `code`, *nghiêng*, $công thức$.
Không sửa tay file .docx — sửa src/make_report.py rồi chạy lại cả hai script.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FONT = "Times New Roman"
BODY_PT = 13
TEXT_WIDTH_CM = 16.0           # A4 21 cm − lề trái 3 − lề phải 2
MAX_IMG_H_CM = 19.0            # chiều cao ảnh tối đa (trang dùng được ~25,7 cm)

LATEX = [  # công thức trong báo cáo -> chữ thường (Word hiển thị được, không cần equation editor)
    (r"\operatorname{trace}", "trace"), (r"\det", "det"), (r"\kappa", "κ"), (r"\gamma", "γ"),
    (r"\varepsilon", "ε"), (r"\,", " "), (r"\\", ""),
]


def latex_to_text(s: str) -> str:
    for a, b in LATEX:
        s = s.replace(a, b)
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    return s.replace("{", "").replace("}", "")


# ===================================================================== định dạng chung
def setup(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(3), Cm(2)
    sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)
    st = doc.styles
    normal = st["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.2
    for lvl, size in ((0, 20), (1, 16), (2, 14), (3, 13)):
        s = st["Title" if lvl == 0 else f"Heading {lvl}"]
        s.font.name, s.font.size, s.font.bold = FONT, Pt(size), True
        s.font.color.rgb = RGBColor(0, 0, 0)
        rf = s.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):   # font theme đè lên font đặt tay
            rf.attrib.pop(qn(a), None)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)
        s.paragraph_format.space_before = Pt(12 if lvl else 0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
    # số trang ở chân trang
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(p.add_run(), "PAGE")


def _field(run, code: str) -> None:
    for tag, attr in (("w:fldChar", "begin"), ("w:instrText", code), ("w:fldChar", "separate"),
                      ("w:t", "1"), ("w:fldChar", "end")):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        else:
            el.text = attr
            if tag == "w:instrText":
                el.set(qn("xml:space"), "preserve")
        run._r.append(el)


def add_toc(doc: Document) -> None:
    """Mục lục tự động (Word cập nhật khi mở: chuột phải -> Update Field, hoặc F9)."""
    t = doc.add_paragraph()                       # KHÔNG dùng style Heading -> không tự vào mục lục
    r = t.add_run("Mục lục")
    r.bold, r.font.size = True, Pt(16)
    p = doc.add_paragraph()
    _field(p.add_run(), r'TOC \o "1-2" \h \z \u')
    p.runs[0]._r.findall(qn("w:t"))[0].text = "(Nhấn chuột phải → Update Field để hiện mục lục)"
    # yêu cầu Word tự cập nhật trường khi mở file
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)
    doc.add_page_break()


def shade(cell, hex_fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


# ===================================================================== nội dung dòng
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$|\[[^\]]+\]\([^)]+\)|\*[^*\s][^*]*\*)")


def add_inline(p, text: str, bold: bool = False, size: float | None = None) -> None:
    """**đậm**, *nghiêng*, `code`, $công thức$, [nhãn](link) -> run tương ứng."""
    for part in INLINE.split(text):
        if not part:
            continue
        b, it, mono = bold, False, False
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            part, it = latex_to_text(part[1:-1]), True
        elif part.startswith("[") and "](" in part:
            part = part[1:part.index("](")]                     # giữ nhãn, bỏ link nội bộ markdown
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, it = part[1:-1], True
        r = p.add_run(part)
        r.bold, r.italic = b, it
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt((size or BODY_PT) - 2)
        elif size:
            r.font.size = Pt(size)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    head, body = rows[0], [r for r in rows[2:]]
    n = len(head)
    t = doc.add_table(rows=1 + len(body), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    size = 11 if n <= 4 else (10 if n <= 6 else 9)
    # độ rộng cột theo độ dài nội dung, tổng = bề rộng trang
    lens = [max(len(re.sub(r"[*`]", "", (r[i] if i < len(r) else ""))) for r in [head] + body) for i in range(n)]
    lens = [min(max(l, 4), 45) for l in lens]
    widths = [TEXT_WIDTH_CM * l / sum(lens) for l in lens]
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for ri, r in enumerate([head] + body):
        for ci in range(n):
            cell = t.cell(ri, ci)
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            add_inline(p, r[ci] if ci < len(r) else "", bold=(ri == 0), size=size)
            if ri == 0:
                shade(cell, "D9E2F3")
    # lặp hàng tiêu đề khi bảng sang trang
    trPr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)
    doc.add_paragraph()


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


# ===================================================================== chuyển đổi
def convert(md_path: Path, out_path: Path, toc: bool) -> dict:
    doc = Document()
    setup(doc)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    stats = {"headings": 0, "tables": 0, "images": 0, "missing_images": []}
    i, first_h1 = 0, True
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):                                       # khối code
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(lines[i])
                r.font.name, r.font.size = "Consolas", Pt(10)
                i += 1
            i += 1
            doc.add_paragraph()
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lvl, text = len(m.group(1)), m.group(2)
            if lvl == 1 and first_h1:
                p = doc.add_paragraph(style="Title")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(p, text)
                first_h1 = False
            elif text.strip().lower() == "mục lục" and toc:           # thay mục lục markdown bằng mục lục Word
                add_toc(doc)
                i += 1
                while i < len(lines) and (lines[i].strip() == "" or re.match(r"^\d+\.\s+\[", lines[i].strip())):
                    i += 1
                continue
            else:
                if lvl == 2 and stats["headings"] and toc:
                    doc.add_page_break()                               # mỗi chương sang trang mới
                p = doc.add_paragraph(style=f"Heading {min(lvl - 1, 3) if lvl > 1 else 1}")
                add_inline(p, text)
                stats["headings"] += 1
            i += 1
            continue
        if s.startswith("|"):                                         # bảng
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            stats["tables"] += 1
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)
        if m:                                                         # ảnh
            img = (md_path.parent / m.group(2)).resolve()
            if img.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                from PIL import Image
                with Image.open(img) as im:
                    w_px, h_px = im.size
                width = min(TEXT_WIDTH_CM, MAX_IMG_H_CM * w_px / h_px)   # ảnh cao: giới hạn chiều cao để
                p.add_run().add_picture(str(img), width=Cm(width))     # hình + chú thích vừa một trang
                stats["images"] += 1
            else:
                stats["missing_images"].append(str(img))
            i += 1
            continue
        if s.startswith("*Hình —"):                                   # chú thích hình
            cap = re.sub(r"\s*\(`[^`]+`\)\s*$", "", s).strip("*")
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(cap.replace("Hình —", f"Hình {stats['images']}."))
            r.italic, r.font.size = True, Pt(11)
            i += 1
            continue
        if s.startswith(">"):                                         # trích dẫn
            text = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                text.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_inline(p, " ".join(text), size=BODY_PT - 1)
            for r in p.runs:
                r.italic = True
            continue
        m = re.match(r"^(\s*)(- |\d+\.\s)(.*)$", ln)
        if m:                                                         # danh sách (+ dòng tiếp theo thụt lề)
            text = m.group(3)
            i += 1
            while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() \
                    and not re.match(r"^\s*(- |\d+\.\s)", lines[i]):
                text += " " + lines[i].strip()
                i += 1
            if m.group(2).startswith("-"):
                p = doc.add_paragraph(style="List Bullet")
            else:
                p = doc.add_paragraph(style="List Number")
            add_inline(p, text)
            continue
        text = s                                                      # đoạn văn: gộp các dòng liền nhau
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|>|```|- |\d+\.\s|\*Hình)", lines[i].strip()):
            text += " " + lines[i].strip()
            i += 1
        text = text.rstrip("\\").rstrip()
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_inline(p, text.replace("  ", " "))
    doc.save(out_path)
    return stats


def main() -> None:
    for name, toc in (("report", True), ("qa", False)):
        md = REPORT / f"{name}.md"
        if not md.exists():
            sys.exit(f"Thiếu {md} — chạy src/make_report.py trước")
        st = convert(md, REPORT / f"{name}.docx", toc)
        print(f"Đã ghi report/{name}.docx — {st['headings']} tiêu đề, {st['tables']} bảng, {st['images']} hình"
              + (f", THIẾU {len(st['missing_images'])} hình" if st["missing_images"] else ""))


if __name__ == "__main__":
    main()
