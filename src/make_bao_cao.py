"""Sinh báo cáo Word theo các mục trong mẫu của giảng viên -> report/bao_cao.docx (bao_cao_nop.docx nếu có thông tin cá nhân). Mọi con số đọc từ CSV/JSON do script sinh ra.

Thông tin trên bìa và phần phân công đọc từ report/thong_tin.json (không đưa lên git vì có thông tin cá nhân); thiếu file thì để trống.

Chạy:
    python src/make_bao_cao.py            # hình + docx
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX  # noqa: E402
from docx.oxml import OxmlElement, parse_xml  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import FIG_DIR, ROOT, TAB_DIR, load_splits  # noqa: E402
from b6_video import N_BOARD  # noqa: E402
from detect import CFG  # noqa: E402
from video import load_config  # noqa: E402
from video_eval import gt_at, load_gt, pooled  # noqa: E402

OUT, VID = ROOT / "outputs", ROOT / "data" / "videos"
TEST = ["video_02", "video_03"]
NAMES = ["Tốc độ 20", "Tốc độ 30", "Tốc độ 50", "Tốc độ 70", "Tốc độ 80", "Ưu tiên giao lộ kế", "Nhường đường", "STOP",
         "Cấm đi ngược chiều", "Nguy hiểm khác", "Công trường", "Thú hoang", "Rẽ phải phía trước", "Chỉ đi thẳng", "Đi bên phải"]

# (video, giây, mô tả, nguyên nhân, hướng khắc phục) — đã xem từng khung hình
ERRORS = [
    ("video_02", 55.0, "Biển tốc độ 60 (ngoài 15 lớp) bị nhận là “Tốc độ 80”.",
     "Số 60 và 80 gần giống nhau; lớp 60 không có trong tập 15 lớp.", "Mở rộng đủ các lớp tốc độ của GTSRB."),
    ("video_02", 100.48, "Hình người đi bộ trên bảng nội quy công trường bị nhận là “Chỉ đi thẳng”.",
     "Hình tròn xanh có hình trắng đứng ở giữa, ở cỡ nhỏ rất giống mũi tên thẳng.",
     "Thêm các biển tròn xanh khác vào lớp “khác”."),
    ("video_02", 66.56, "Chữ V trong “DRIVE-IN” trên bảng hiệu bị nhận là “Nhường đường”.",
     "Chữ V đỏ trên nền trắng có hình dạng giống tam giác ngược viền đỏ.",
     "Dùng thêm vùng xung quanh ứng viên để nhận ra dòng chữ."),
    ("video_02", 22.8, "Một đoạn mặt đường sát đuôi xe trước bị nhận là “Đi bên phải”.",
     "Mặt đường ngả xanh, vạch kẻ trắng chạy chéo giống mũi tên của lớp 38.",
     "Kiểm tra độ tròn của vùng màu cho ba lớp biển xanh."),
    ("video_02", 49.52, "Một biển “Đi bên phải” bị tách thành ba track.",
     "Mũi tên trắng chia nền xanh thành nhiều mảnh; có đoạn dài các mảnh đều bị xếp vào “khác” nên track bị ngắt quá lâu, "
     "không nối lại được.", "Gộp các ứng viên lồng nhau trước khi phân loại."),
    ("video_02", 100.5, "Bỏ sót biển “Công trường”.",
     "Tấm bảng đỏ gắn sát cạnh biển dính vào cùng một vùng màu nên hộp bị lệch; một trong hai mạng xếp ảnh cắt vào “khác”.",
     "Tách vùng theo góc và cạnh thay vì chỉ theo màu."),
    ("video_02", 93.4, "Bỏ sót biển “Nhường đường”, xuất hiện khoảng 2 s.",
     "Biển nghiêng, viền trên ngả cam nên mask chỉ giữ được dải viền trên.",
     "Nới dải Hue đỏ về phía cam; ghép các mảnh viền trước khi cắt."),
    ("video_01", 164.6, "Bỏ sót biển “Đi bên phải” trên đảo giao thông.",
     "Biển xoay gần vuông góc với camera, chỉ rộng khoảng 10 px, màu nhạt nên không tạo được vùng ứng viên.",
     "Xử lý ở độ phân giải gốc 1080p; dùng bộ phát hiện học sâu."),
]
SHOTS = [("video_02", 26.8, "“Nhường đường” bị nghiêng"), ("video_03", 19.6, "“Nguy hiểm khác”"),
         ("video_03", 26.5, "“Nhường đường” trên sườn dốc")]


def vn(x: float, n: int = 1) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def pct(x: float) -> str:
    return vn(100 * x, 1) + "%"


def frame_at(path: Path, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * cap.get(cv2.CAP_PROP_FPS)))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Không đọc được khung {t} s của {path}")
    return f


# ===================================================================== hình
def fig_pipeline(path: Path) -> None:
    """Hai hàng: 4 khối từ trái sang phải, 3 khối quay lại từ phải sang trái."""
    boxes = [("Đọc video MP4", 0, 1), ("Tách màu HSV\n(đỏ, xanh)", 1, 1), ("Tìm và lọc\nvùng liên thông", 2, 1),
             ("Hai CNN 16 lớp,\nNMS", 3, 1), ("Theo dõi\n(ghép track)", 3, 0), ("Bỏ phiếu lớp,\nchờ đủ min_hits", 2, 0),
             ("Ghi MP4, CSV,\nảnh bằng chứng", 1, 0)]
    w, h = 0.76, 0.56
    with plt.rc_context({"font.family": "Times New Roman"}):
        fig, ax = plt.subplots(figsize=(6.3, 1.75))
        for i, (t, x, y) in enumerate(boxes):
            ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec="black", lw=0.9))
            ax.text(x, y, t, ha="center", va="center", fontsize=11)
            if i:
                _, a, b = boxes[i - 1]
                sx, sy = np.sign(x - a), np.sign(y - b)
                ax.annotate("", (x - sx * w / 2, y - sy * h / 2), (a + sx * w / 2, b + sy * h / 2),
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, shrinkA=0, shrinkB=0))
        ax.set_xlim(-0.42, 3.42), ax.set_ylim(-0.32, 1.32), ax.axis("off")
        ax.set_position([0, 0, 1, 1])
        fig.savefig(path, dpi=300), plt.close(fig)


def fig_data(path: Path) -> None:
    """Khung gốc + hộp ground truth (xanh lá) + mép dưới ROI (vàng)."""
    gt, out = load_gt(), []
    for v, t in (("video_01", 6.0), ("video_02", 100.0)):
        f = frame_at(VID / f"{v}.mp4", t)
        for e in gt[v]:
            if e["start"] <= t <= e["end"]:
                x, y, s = gt_at(e, t)
                p, q = (int(x - s / 2 - 4), int(y - s / 2 - 4)), (int(x + s / 2 + 4), int(y + s / 2 + 4))
                cv2.rectangle(f, p, q, (0, 230, 0), 3)
                cv2.putText(f, e["id"], (p[0], p[1] - 8), 0, 0.9, (0, 230, 0), 2, cv2.LINE_AA)
        r = load_config(ROOT / "config" / "config.json")["roi"]
        cv2.line(f, (0, int(r[3] * f.shape[0])), (f.shape[1], int(r[3] * f.shape[0])), (0, 230, 255), 3)
        out.append(cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA))
    cv2.imencode(".jpg", np.hstack([out[0], np.full((540, 12, 3), 255, np.uint8), out[1]]))[1].tofile(str(path))


def error_crop(v: str, t: float) -> np.ndarray:
    """Khung kết quả có hộp của hệ thống; lỗi bỏ sót thì vẽ hộp ground truth màu đỏ. Phóng to quanh chỗ lỗi."""
    f = frame_at(OUT / f"{v}_annotated.mp4", t)
    fps = json.loads((OUT / f"{v}_summary.json").read_text(encoding="utf-8"))["fps_video"]
    d = pd.read_csv(OUT / f"{v}_detections.csv", encoding="utf-8-sig")
    d = d[(d["frame"] - round(t * fps)).abs() <= 1].drop_duplicates("track_id")
    miss = {("video_02", 100.5): "V2-04", ("video_02", 93.4): "V2-03", ("video_01", 164.6): "V1-10"}.get((v, t))
    if miss:
        x, y, s = gt_at(next(e for e in load_gt()[v] if e["id"] == miss), t)
        cv2.rectangle(f, (int(x - s / 2 - 6), int(y - s / 2 - 6)), (int(x + s / 2 + 6), int(y + s / 2 + 6)), (0, 0, 255), 2)
    else:
        if d.empty:
            raise ValueError(f"Không có hộp nào ở {v} {t} s")
        r = d.sort_values("score").iloc[-1]
        x, y, s = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, max(r.x2 - r.x1, r.y2 - r.y1)
    H, W = f.shape[:2]
    w = int(np.clip(5 * s, 320, W))
    h = w * 9 // 16
    x0, y0 = int(np.clip(x - w / 2, 0, W - w)), int(np.clip(y - h / 2, 0, H - h))
    return cv2.resize(f[y0:y0 + h, x0:x0 + w], (640, 360), interpolation=cv2.INTER_CUBIC)


def fig_errors(path: Path) -> None:
    im = []
    for i, (v, t, *_) in enumerate(ERRORS, 1):
        c = cv2.copyMakeBorder(error_crop(v, t), 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.rectangle(c, (5, 5), (55, 55), (255, 255, 255), -1)
        cv2.putText(c, str(i), (16, 44), 0, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
        im.append(c)
    im += [np.full_like(im[0], 255)] * (-len(im) % 3)
    cv2.imencode(".jpg", np.vstack([np.hstack(im[k:k + 3]) for k in range(0, len(im), 3)]))[1].tofile(str(path))


# ===================================================================== docx
def shade(cell, fill: str = "E7E6E6") -> None:
    sh = OxmlElement("w:shd")
    for k, v in (("val", "clear"), ("color", "auto"), ("fill", fill)):
        sh.set(qn(f"w:{k}"), v)
    cell._tc.get_or_add_tcPr().append(sh)


def field(p, code: str, text: str = "1") -> None:
    for kind in ("begin", None, "separate", "text", "end"):
        r = p.add_run()
        if kind is None:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = f" {code} "
        elif kind == "text":
            r.text = text
            continue
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        r._r.append(e)


# ---- công thức Word: ghép các mảnh XML
def mr(t: str, plain: bool = False) -> str:
    return f'<m:r>{"<m:rPr><m:sty m:val=%sp%s/></m:rPr>" % (chr(34), chr(34)) if plain else ""}<m:t xml:space="preserve">{t}</m:t></m:r>'


def frac(a: str, b: str) -> str:
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def sub(a: str, b: str) -> str:
    return f"<m:sSub><m:e>{mr(a)}</m:e><m:sub>{mr(b)}</m:sub></m:sSub>"


class Doc:
    """Định dạng: Times New Roman 13, giãn dòng 1.2, A4 lề trái 3 cm, bìa có khung, bảng kẻ đen tiêu đề xám."""

    def __init__(self):
        self.d, self.nh, self.nb = Document(), 0, 0
        st = self.d.styles
        for name, size, bold, italic, before, after, line in (
                ("Normal", 13, False, False, 0, 6, 1.2), ("Heading 1", 16, True, False, 16, 8, 1.0),
                ("Heading 2", 14, True, False, 14, 6, 1.0), ("Heading 3", 13, True, True, 8, 4, 1.0),
                ("Caption", 11.5, False, True, 4, 10, 1.0)):
            s = st[name]
            s.font.name, s.font.size, s.font.bold, s.font.italic = "Times New Roman", Pt(size), bold, italic
            s.font.color.rgb = RGBColor(0, 0, 0)
            f = s.element.get_or_add_rPr().get_or_add_rFonts()
            for k in list(f.attrib):
                if "Theme" in k:
                    del f.attrib[k]
            for k in ("ascii", "hAnsi", "eastAsia", "cs"):
                f.set(qn(f"w:{k}"), "Times New Roman")
            pf = s.paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
        st["Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lang = OxmlElement("w:lang")
        lang.set(qn("w:val"), "vi-VN")
        st["Normal"].element.get_or_add_rPr().append(lang)
        self.page(self.d.sections[0], left=2)

    @staticmethod
    def page(s, left: float = 3) -> None:
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(left), Cm(2), Cm(2), Cm(2)
        s.header_distance = s.footer_distance = Cm(1)

    def runs(self, p, text: str, size=None, todo: bool = False):
        for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
            if part:
                r = p.add_run(part.strip("*`") if part[0] in "*`" else part)
                r.bold = True if part.startswith("**") else None
                if part[0] == "`":
                    r.font.name, r.font.size = "Courier New", Pt(11)
                elif size:
                    r.font.size = Pt(size)
                if todo:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    def p(self, text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, todo=False):
        p = self.runs(self.d.add_paragraph(), text, size, todo)
        p.alignment = align
        return p

    def h(self, text: str, level: int):
        return self.d.add_heading(text, level)

    def eq(self, xml: str) -> None:
        p = self.d.add_paragraph()
        p.paragraph_format.line_spacing = 1.0
        ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
        p._p.append(parse_xml(f'<m:oMathPara xmlns:m="{ns}"><m:oMath>{xml}</m:oMath></m:oMathPara>'))

    def cap(self, kind: str, text: str):
        n = self.nh = self.nh + 1 if kind == "Hình" else self.nh
        if kind == "Bảng":
            n = self.nb = self.nb + 1
        p = self.d.add_paragraph(style="Caption")
        p.add_run(f"{kind} {n}. ").bold = True
        p.add_run(text)
        if kind == "Bảng":
            p.paragraph_format.keep_with_next = True
        return p

    def img(self, path: Path, text: str, width: float = 16.0) -> None:
        p = self.d.add_paragraph()
        p.alignment, p.paragraph_format.line_spacing, p.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, 1.0, True
        p.add_run().add_picture(str(path), width=Cm(width))
        self.cap("Hình", text)

    def table(self, head: list, rows: list, widths: list, caption: str | None = None, left: tuple = (0,), size=11.5,
              keep: bool = True) -> None:
        if caption:
            self.cap("Bảng", caption)
        t = self.d.add_table(rows=0, cols=len(head))
        t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.CENTER, False
        for i, vals in enumerate([head] + rows):
            tr = t.add_row()
            pr = tr._tr.get_or_add_trPr()
            pr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                pr.append(OxmlElement("w:tblHeader"))
            for j, (c, v) in enumerate(zip(tr.cells, vals)):
                c.width, c.vertical_alignment = Cm(widths[j]), WD_ALIGN_VERTICAL.CENTER
                p, f = c.paragraphs[0], c.paragraphs[0].paragraph_format
                f.space_before = f.space_after = Pt(2.5)
                f.line_spacing = 1.0
                f.keep_with_next = i == 0 or (keep and len(rows) <= 6 and i < len(rows))
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i and j in left else WD_ALIGN_PARAGRAPH.CENTER
                self.runs(p, f"**{v}**" if i == 0 else str(v), size)
                if i == 0:
                    shade(c)
        q = self.d.add_paragraph()
        q.paragraph_format.space_after, q.paragraph_format.line_spacing = Pt(0), Pt(8)


def numbers() -> dict:
    n = {}
    for k, d in (("base", OUT / "baseline"), ("lan1", OUT / "thu_lan1"), ("lan2", OUT / "thu_lan2"), ("final", OUT)):
        m = pd.read_csv(d / "eval_metrics.csv", encoding="utf-8-sig").set_index("video")
        n[k] = {v: m.loc[v].to_dict() for v in ("video_01", *TEST)}
        n[k]["test"] = pooled([n[k][v] for v in TEST])
    f = pd.read_csv(TAB_DIR / "video_fps.csv")
    for k, c in (("base", "baseline"), ("lan1", "thu_lan1"), ("lan2", "thu_lan2"), ("final", "config")):
        g = f[f["config"] == c].set_index("video")
        n[k]["fps"] = {**g["fps"].to_dict(), "test": g["frames"].sum() / (g["frames"] * g["ms"] / 1000).sum()}
        n["n_fps"] = int(g["frames"].iloc[0])
    return n


def thong_tin() -> dict:
    f = ROOT / "report" / "thong_tin.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def cover(D: Doc) -> None:
    C, R = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT

    def line(text, size=14, align=C, before=0, after=0, todo=False):
        p = D.p(text, align, size, todo)
        f = p.paragraph_format
        f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), 1.15
        f.left_indent = f.right_indent = Cm(0.3)
    line("ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH")
    line("**TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN**")
    line("**KHOA ĐIỆN TỬ - VIỄN THÔNG**")
    line("**MÔN HỌC: THỊ GIÁC MÁY TÍNH**")
    line("**BÁO CÁO BÀI TẬP LỚN**", 24, before=70, after=4)
    line("**HỆ THỐNG PHÂN TÍCH GIAO THÔNG\nTHÔNG MINH TỪ VIDEO**", 16, after=4)
    line("**Chủ đề: Nhận dạng biển báo giao thông**", 16, after=6)
    line("(Đề tài tự chọn, ngoài danh mục T01–T08)", 12, after=28)
    t, dots = thong_tin(), "." * 40
    for k in ("Giảng viên hướng dẫn", "Lớp / Nhóm", "Link mã nguồn", "Link video demo", "Ngày nộp"):
        line(f"{k}: {t.get(k, dots)}", 13, WD_ALIGN_PARAGRAPH.LEFT, after=3)
    line("**Danh sách thành viên nhóm**", 13, before=16, after=6)
    D.table(["TT", "Họ và tên", "MSSV", "Vai trò chính", "Đóng góp (%)"],
            [[i, m["ten"], m["mssv"], m["vai_tro"], m["dong_gop"]] for i, m in enumerate(t.get("thanh_vien", []), 1)] or [[1, "", "", "", ""]],
            [1.1, 5, 2.6, 5.4, 2.2], left=(1, 3))
    s = D.d.sections[0]
    st = D.d.settings.element                                # khung bìa không bao quanh số trang
    st.insert(1 if st[0].tag == qn("w:zoom") else 0, OxmlElement("w:bordersDoNotSurroundFooter"))
    b = OxmlElement("w:pgBorders")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "8"), ("space", "4"), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    s._sectPr.find(qn("w:pgMar")).addnext(b)
    p = s.footer.paragraphs[0]
    p.alignment = R
    field(p, "PAGE")
    for r in p.runs:
        r.bold, r.font.size, r.font.color.rgb = True, Pt(11), RGBColor(0x80, 0x80, 0x80)
    new = D.d.add_section(WD_SECTION.NEW_PAGE)
    new._sectPr.remove(new._sectPr.find(qn("w:pgBorders")))
    D.page(new)
    p = D.p("**MỤC LỤC**", C, 16)
    p.paragraph_format.space_after = Pt(10)
    field(D.d.add_paragraph(), r'TOC \o "1-2" \h \z \u', "Nhấn chuột phải, chọn Update Field để hiện mục lục")
    D.d.add_page_break()


def build(path: Path) -> None:
    n = numbers()
    base, lan1, lan2, fin = n["base"], n["lan1"], n["lan2"], n["final"]
    B, L, L2, F = base["test"], lan1["test"], lan2["test"], fin["test"]
    cfg, b_cfg = load_config(ROOT / "config" / "config.json"), load_config(ROOT / "config" / "baseline.json")
    dt, tr = cfg["detect"], cfg["track"]
    vm = pd.read_csv(TAB_DIR / "video_model.csv").iloc[-1]
    tune = pd.read_csv(TAB_DIR / "video_tuning.csv")
    n_tune, tune = len(tune), tune.iloc[0]
    res = pd.read_csv(TAB_DIR / "results.csv").set_index("experiment")
    knn = pd.read_csv(TAB_DIR / "baseline.csv").set_index("experiment").loc["baseline_gray2304_knn3"]
    sp = {k: len(v) for k, v in load_splits().items() if k in ("train", "val", "test")}
    gt = load_gt()
    scored = {v: sum(e["max_size"] >= 20 for e in gt[v]) for v in gt}
    info = {v: json.loads((OUT / f"{v}_summary.json").read_text(encoding="utf-8")) for v in ("video_01", *TEST)}
    dur = {v: i["frames"] / i["fps_video"] for v, i in info.items()}

    def bad(m):
        return int(m["khung_cong_bo"] - m["khung_dung"])
    D = Doc()
    cover(D)

    D.h("CHƯƠNG 1. GIỚI THIỆU VÀ XÁC ĐỊNH BÀI TOÁN", 1)
    D.h("1.1. Mô tả bài toán và mục tiêu", 2)
    D.p("Biển báo giao thông xuất hiện trong video camera hành trình chỉ vài giây, lúc đầu rất nhỏ, sau đó lớn dần khi xe tới "
        "gần. Bài toán của đề tài là tìm các biển này trong video, cho biết đó là biển gì và theo dõi mỗi biển bằng một mã ID "
        "cho đến khi nó ra khỏi khung hình.")
    D.p("Đầu vào là video MP4 1280×720 quay từ camera gắn trên xe đang chạy. Đầu ra gồm video có vẽ khung, tên biển và độ tin "
        "cậy; file CSV ghi kết quả từng khung hình; file CSV ghi mỗi biển một dòng; và ảnh cắt của từng biển để làm bằng chứng.")
    D.p("Phần nhận dạng trên ảnh tĩnh đã được làm trước với bộ dữ liệu GTSRB. Nếu áp thẳng cách làm đó lên từng khung hình thì "
        "số báo nhầm rất lớn, nên mục tiêu chính của phần video là giảm báo nhầm mà vẫn giữ được các biển thật, sau đó đo lại "
        "bằng ground truth.")
    D.h("1.2. Phạm vi và các giả định", 2)
    D.p("Hệ thống nhận dạng 15 lớp biển của GTSRB, liệt kê trong Bảng 1. Các biển khác xuất hiện trong video phải bị bỏ qua; nếu "
        "hệ thống gán chúng vào một trong 15 lớp thì tính là báo nhầm.")
    D.table(["Nhóm", "Các lớp"], [["Tròn viền đỏ", ", ".join(NAMES[:5])], ["Tam giác", ", ".join(NAMES[i] for i in (5, 9, 10, 11))],
                                  ["Tròn xanh", ", ".join(NAMES[12:])], ["Hình riêng", ", ".join(NAMES[6:9])]], [3.5, 12.5],
            "Các lớp biển báo được xét", left=(0, 1))
    D.p(f"Video quay ban ngày, camera hướng về phía trước. Chỉ xử lý {vn(100 * cfg['roi'][3], 0)}% phía trên khung hình vì phần "
        f"dưới là mặt đường và nắp ca-pô. Biển có cạnh từ {tr['min_size_px']} px trở lên mới được đưa ra kết quả, và từ 20 px trở "
        "lên mới tính vào điểm đánh giá.")

    D.h("CHƯƠNG 2. DỮ LIỆU KIỂM THỬ VÀ GROUND TRUTH", 1)
    D.h("2.1. Dữ liệu video", 2)
    role = {"video_01": "Tinh chỉnh", "video_02": "Kiểm thử", "video_03": "Kiểm thử"}
    note = {"video_01": "Qua thị trấn, trời nhiều mây, có biển LED", "video_02": "Đường ngoại ô, lối vào bệnh viện, nhiều bảng "
            "quảng cáo", "video_03": "Đường tỉnh vùng đồi, ít biển"}
    D.table(["Tên video", "Vai trò", "Độ phân giải", "FPS", "Thời lượng", "Đặc điểm cảnh"],
            [[f"{v}.mp4", role[v], f"{i['width']}×{i['height']}", vn(i["fps_video"], 0), f"{vn(dur[v])} s", note[v]]
             for v, i in info.items()], [2.9, 2.1, 2.5, 1.2, 2.2, 5.1], "Các video sử dụng", left=(0, 5))
    D.p(f"Tổng thời lượng là {vn(sum(dur.values()))} s, khoảng {vn(sum(dur.values()) / 60)} phút. Cả ba video do Christoph "
        "Waghubinger quay ở Áo và đăng trên Wikimedia Commons theo giấy phép CC BY-SA 4.0 [2]. Bản gốc 1080p được chuyển sang MP4 "
        "720p trước khi xử lý.")
    D.p(f"Để huấn luyện bộ phân loại, đề tài dùng {vn3(sum(sp.values()))} ảnh GTSRB [1] thuộc 15 lớp, chia thành "
        f"{vn3(sp['train'])} ảnh train, {vn3(sp['val'])} ảnh val và {vn3(sp['test'])} ảnh test. GTSRB chụp mỗi biển thành một chuỗi "
        "khoảng 30 ảnh gần giống nhau, nên việc chia được làm theo chuỗi; nếu chia ngẫu nhiên từng ảnh thì ảnh của cùng một biển "
        "sẽ nằm ở cả train và test, kết quả bị cao giả.")
    D.h("2.2. Cách tạo ground truth", 2)
    D.p("Nhãn nháp được đặt trên khung hình phóng to tại các mốc cách nhau khoảng 1 giây, trước khi chạy bộ nhận dạng trên video. "
        "Giữa hai mốc, vị trí biển được nội suy bằng so khớp mẫu (`refine_labels.py`), không dùng kết quả của bộ nhận dạng để "
        f"tránh thiên lệch. Có {sum(scored.values())} biển được tính điểm, gồm {scored['video_01']} biển ở video_01, "
        f"{scored['video_02']} ở video_02 và {scored['video_03']} ở video_03. Một biển nữa ở cuối video_03 chỉ khoảng 12 px nên "
        "không tính.")
    if "ra_soat" in thong_tin():
        D.p(thong_tin()["ra_soat"])
    D.img(FIG_DIR / "fig_video_data.jpg", "Ground truth (khung xanh) và mép dưới của vùng xử lý (đường vàng) ở video_01 và video_02")
    D.h("2.3. Cách tính đúng, sai", 2)
    D.p("Mỗi biển thật là một sự kiện. Một track được tính đúng (TP) nếu ít nhất 50% số khung của nó trùng lớp và trùng vị trí với "
        "cùng một biển thật, trong đó tâm lệch không quá kích thước biển và thời gian lệch không quá 0,5 s. Track không khớp biển "
        "nào, hoặc track thứ hai của một biển đã đếm, là báo nhầm (FP). Biển không có track nào khớp là bỏ sót (FN). Từ đó tính:")
    D.eq(mr("Precision = ", 1) + frac(mr("TP", 1), mr("TP + FP", 1)) + mr("      Recall = ", 1) + frac(mr("TP", 1), mr("TP + FN", 1))
         + mr("      ") + mr("F1 = ", 1) + frac(mr("2 · Precision · Recall", 1), mr("Precision + Recall", 1)))

    D.h("CHƯƠNG 3. PHƯƠNG PHÁP VÀ KIẾN TRÚC HỆ THỐNG", 1)
    D.h("3.1. Sơ đồ khối tổng thể", 2)
    D.p("Mỗi khung hình đi qua các bước ở Hình 2. Hai bước đầu tìm những vùng có màu và hình dạng giống biển báo, mạng CNN quyết "
        "định đó là biển gì, còn bước theo dõi gom kết quả của nhiều khung lại.")
    D.img(FIG_DIR / "fig_video_pipeline.png", "Sơ đồ khối của hệ thống", 15.0)
    D.h("3.2. Mô hình và thuật toán", 2)
    D.h("a) Tìm vùng ứng viên", 3)
    D.p("Ảnh được chuyển sang không gian HSV vì Hue ít thay đổi theo độ sáng hơn RGB. Theo thang của OpenCV, màu đỏ nằm ở hai đầu "
        "vòng Hue (0–10 và 170–179) nên phải lấy hai khoảng rồi gộp lại; màu xanh lấy từ 100 đến 130. Ngoài ra còn cần độ bão hòa "
        f"đủ lớn: S ≥ {dt['s_min']} với đỏ và S ≥ {dt['bs_min']} với xanh.")
    e0, e1 = cfg["extra_passes"]
    D.p(f"Một bộ ngưỡng không đủ cho mọi điều kiện sáng, nên hệ thống quét thêm hai lượt: một lượt ngưỡng thấp (S ≥ {e0['s_min']} "
        f"và {e0['bs_min']}) cho biển tối hoặc bạc màu, một lượt ngưỡng cao (S ≥ {e1['s_min']} và {e1['bs_min']}) để tách biển khỏi "
        "nền cùng màu. Trên mỗi mask, các vùng liên thông được lọc theo diện tích, tỉ lệ cạnh từ "
        f"{vn(dt['aspect'][0])} đến {vn(dt['aspect'][1])} và tỉ lệ lấp đầy của bao lồi. Hộp trùng nhau giữa ba lượt được bỏ bớt.")
    D.h("b) Phân loại bằng CNN", 3)
    D.p("Bốn cách phân loại trên ảnh cắt sẵn 48×48 được so sánh ở Bảng 3. CNN cho kết quả cao nhất nên được chọn cho phần video. "
        "Mạng gồm năm lớp tích chập 3×3 (32, 32, 64, 64, 128 kênh) và hai lớp nối đầy đủ, khoảng 1,32 triệu tham số, huấn luyện từ "
        "đầu chứ không dùng trọng số có sẵn.")

    def acc(r):
        return [pct(r["accuracy"]), pct(r["macro_f1"])]
    D.table(["Phương pháp", "Accuracy", "Macro-F1"], [["k-NN trên ảnh xám", *acc(knn)], ["k-NN trên đặc trưng HOG", *acc(res.loc["knn3__hog"])],
            ["SVM (RBF) trên đặc trưng HOG", *acc(res.loc["svm_rbf__hog"])], ["CNN 15 lớp", *acc(res.loc["cnn_fc"])]], [8, 3.5, 3.5],
            "So sánh các bộ phân loại trên tập test GTSRB")
    D.p("Mạng 15 lớp luôn phải chọn một biển, kể cả khi đưa vào ảnh cửa sổ hay bảng quảng cáo. Vì vậy bản dùng cho video có thêm "
        f"lớp thứ 16 là “khác”, học từ các biển GTSRB ngoài 15 lớp và hai loại ảnh nền: "
        f"{vn3(int(vm['n_neg_train']))} ảnh cắt từ video_01 và {vn3(N_BOARD['train'])} ảnh bảng hiệu do chương trình tự vẽ (chữ cái, mũi tên, ô màu đỏ hoặc xanh), vì bảng hiệu là thứ "
        "hay bị nhầm nhất. Trên tập "
        f"test GTSRB, mạng này đúng {pct(vm['test15_acc'])} với 15 lớp và loại đúng {pct(vm['other_test_rejected'])} biển ngoài "
        "danh sách.")
    D.p("Bản cuối lấy trung bình xác suất của hai mạng 16 lớp được huấn luyện với hai tập ảnh nền khác nhau. Một vùng chỉ có điểm cao "
        "khi cả hai mạng cùng chọn một lớp, còn những vùng chỉ một mạng nhận nhầm thì điểm giảm xuống dưới ngưỡng.")
    D.h("c) Theo dõi và bỏ phiếu", 3)
    D.p("Vị trí của mỗi track ở khung mới được dự đoán từ vận tốc tâm hộp, rồi ghép với ứng viên có điểm cao nhất theo:")
    D.eq(mr("A = ") + mr("IoU", 1) + mr(" + ") + frac(mr("1"), mr("1 + d")) + mr(",     d = ")
         + frac(mr("khoảng cách hai tâm", 1), mr("cạnh hộp lớn hơn", 1)))
    D.p("Lớp của track không lấy theo một khung mà lấy theo xác suất trung bình của mọi khung đã ghép:")
    D.eq(sub("p̄", "k") + mr(" = ") + frac(mr("1"), mr("n")) + mr(" (") + sub("p", "k,1") + mr(" + … + ") + sub("p", "k,n")
         + mr("),     lớp = ", 1) + mr("arg max", 1) + mr(" ") + sub("p̄", "k"))
    D.p(f"Track chỉ được công bố khi đã xuất hiện ít nhất {tr['min_hits']} khung (khoảng {vn(tr['min_hits'] / 25)} s), xác suất trung bình từ "
        f"{vn(dt['conf'])} trở lên và lớp thắng không phải “khác”. Nhờ vậy những lần nhận nhầm chỉ thoáng qua một vài khung bị loại. "
        f"Nếu một biển mất dấu rồi hiện lại gần chỗ cũ với cùng lớp trong vòng {tr['stitch_gap']} khung thì nó giữ nguyên ID, để một biển "
        "không bị đếm thành nhiều lần.")
    D.h("d) Tham số cấu hình", 3)
    D.table(["Thành phần", "Công nghệ sử dụng", "Tham số chính trong config.json"], [
        ["Phát hiện", "Ngưỡng màu HSV, vùng liên thông, hai CNN 16 lớp", f"conf = {dt['conf']}; min_area_px = {dt['min_area_px']}; nms_iou = "
         f"{CFG['nms_iou']}; 3 lượt ngưỡng"],
        ["Theo dõi", "Ghép tham lam theo IoU và khoảng cách tâm", f"min_hits = {tr['min_hits']}; max_age = {tr['max_age']}; stitch_gap = {tr['stitch_gap']}; iou_min = "
         f"{tr['iou_min']}"],
        ["Xử lý đặc thù", "Bỏ phiếu lớp theo track, lớp “khác”", f"min_size_px = {tr['min_size_px']}; roi = {cfg['roi']}"],
        ["Xuất kết quả", "OpenCV, Pandas, Pillow", "MP4, CSV, ảnh JPG"]], [2.9, 6.1, 7], "Các thành phần và tham số", left=(0, 1, 2))
    D.p(f"Cách kết hợp mô hình cùng ba tham số conf, min_hits và stitch_gap được chọn bằng cách thử {n_tune} tổ hợp. Điểm chọn là trung bình của F1 trên "
        "video_01 và tỉ lệ nhận đúng trên 590 ảnh gốc của tập val GTSRB. Tổ hợp được chọn có F1 = "
        f"{pct(tune['f1'])} trên video_01 và đúng {pct(round(tune['gtsrb_val_e2e'] * 590) / 590)} trên tập val. min_hits, max_age và stitch_gap "
        "tính theo video 25 FPS; video có FPS khác thì chương trình tự quy đổi.")
    D.h("3.3. Cấu trúc thư mục và cách chạy", 2)
    tree = ["tsr-project/", "├── config/         bản cuối, baseline và hai lần cải tiến", "├── data/videos/    video đầu vào, labels/ là ground truth",
            "├── data/models/    trọng số CNN", "├── src/", "│   ├── detect.py       tìm ứng viên, phân loại", "│   ├── video.py        theo dõi, xuất MP4 và CSV",
            "│   ├── b6_video.py     huấn luyện CNN 16 lớp", "│   ├── tune_video.py   chọn mô hình và ngưỡng", "│   ├── video_eval.py   so với ground truth",
            "│   └── bench_fps.py    đo FPS", "├── tests/          kiểm thử bằng pytest", "├── outputs/        MP4, CSV, ảnh bằng chứng",
            "├── requirements.txt", "└── README.md"]
    code(D, tree)
    D.p("Các lệnh cài đặt, chạy một video, và chấm điểm (PowerShell, đứng tại thư mục tsr-project):")
    code(D, ["py -3.12 -m venv .venv", r".\.venv\Scripts\pip install -r requirements.txt",
             r".\.venv\Scripts\python src/video.py --input data/videos/video_02.mp4", r".\.venv\Scripts\python src/video_eval.py --videos video_02 video_03"])

    D.h("CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM VÀ ĐÁNH GIÁ ĐỊNH LƯỢNG", 1)
    D.h("4.1. Môi trường phần cứng và cách đo hiệu năng", 2)
    D.table(["CPU", "GPU / VRAM", "RAM", "Hệ điều hành / Python"], [["Intel Core i5-12450HX", "RTX 3050 Laptop 6 GB (không dùng)", "24 GB",
            "Windows 11 / Python 3.12"]], [4.2, 4.8, 2, 5], "Cấu hình máy chạy thử", left=())
    D.p(f"Chương trình chạy hoàn toàn trên CPU. FPS được đo trên {n['n_fps']} khung liên tiếp của mỗi video, bỏ 20 khung đầu, mỗi lần "
        "chỉ chạy một cấu hình. Thời gian tính gồm chuyển màu, tìm ứng viên, phân loại và theo dõi; không tính giải mã, vẽ khung và "
        "ghi file.")
    D.h("4.2. Kết quả định lượng so với ground truth", 2)
    D.table(["Video kiểm thử", "TP", "FP", "FN", "Precision", "Recall", "F1", "FPS"],
            [[lab, int(fin[k]["tp"]), int(fin[k]["fp"]), int(fin[k]["fn"]), pct(fin[k]["precision"]), pct(fin[k]["recall"]), pct(fin[k]["f1"]),
              vn(fin["fps"][k])] for lab, k in (("video_02.mp4", "video_02"), ("video_03.mp4", "video_03"), ("Gộp hai video", "test"))],
            [3.7, 1.2, 1.2, 1.2, 2.4, 2.2, 2, 1.7], "Kết quả trên hai video kiểm thử")
    D.p(f"Hệ thống tìm được {int(F['tp'])} trong {int(F['n_bien'])} biển và báo nhầm {int(F['fp'])} lần, F1 đạt {pct(F['f1'])}. Ở video_03 cả "
        f"{int(fin['video_03']['tp'])} biển đều đúng và không có báo nhầm. Toàn bộ báo nhầm nằm ở video_02, nơi có nhiều bảng quảng cáo và bảng "
        f"chỉ dẫn. Tính theo từng khung hình thì precision là {pct(F['frame_precision'])} nhưng recall chỉ {pct(F['frame_recall'])}: biển "
        "thường chỉ được công bố khi đã lại gần, và có lúc bị mất dấu.")
    D.p(f"Số biển kiểm thử còn ít. Chỉ cần thêm hoặc bớt một biển là recall thay đổi {vn(100 / F['n_bien'], 0)} điểm phần trăm, nên các tỉ "
        f"lệ này chỉ nên xem là ước lượng. Trên video_01, F1 đạt {pct(fin['video_01']['f1'])}, nhưng đây là video dùng để chọn tham số nên "
        "không dùng để kết luận.")
    D.h("4.3. Kết quả trực quan và dữ liệu đầu ra", 2)
    for k, (v, s, c) in enumerate(SHOTS, 1):
        D.img(FIG_DIR / f"fig_video_out{k}.jpg", f"Kết quả trên {v} tại {vn(s)} s: biển {c}", 12.5)
    D.p("Mỗi dòng của file CSV là một biển ở một khung hình. Năm dòng đầu của `video_02_detections.csv` như sau:")
    csv = pd.read_csv(OUT / "video_02_detections.csv", encoding="utf-8-sig", dtype=str).head(5)
    code(D, [",".join(csv.columns), *(",".join(r) for r in csv.values)])
    D.p("Năm dòng này thuộc một track báo nhầm: một đoạn mặt đường bị nhận là biển “Đi bên phải” (trường hợp 4 trong Bảng 7).")

    D.h("CHƯƠNG 5. PHÂN TÍCH LỖI VÀ THỬ NGHIỆM CẢI TIẾN", 1)
    D.h("5.1. Các trường hợp lỗi điển hình", 2)
    D.p(f"Khi xem lại ảnh bằng chứng của {int(fin['video_02']['fp'])} lần báo nhầm ở video_02, có 2 lần là đếm trùng một biển thật, 1 lần là "
        "biển ngoài 15 lớp, 2 lần là bảng hiệu và 1 lần là mặt đường. Tám trường hợp lỗi tiêu biểu được ghi ở Bảng 7, hình tương ứng ở "
        "Hình 6.")
    D.table(["TT", "Video, thời điểm", "Mô tả lỗi", "Nguyên nhân phỏng đoán", "Hướng khắc phục"],
            [[i, f"{v} {vn(s)} s", a, b, c] for i, (v, s, a, b, c) in enumerate(ERRORS, 1)], [1.1, 2.3, 4.2, 4.7, 3.9],
            "Tám trường hợp lỗi", left=(2, 3, 4), size=11)
    D.img(FIG_DIR / "fig_video_errors.jpg", "Tám trường hợp lỗi, đánh số theo Bảng 7. Khung đỏ ở ô 6, 7 và 8 là vị trí của biển bị bỏ sót")
    D.h("5.2. Thử nghiệm cải tiến và so sánh trước, sau", 2)
    D.p("Bản ban đầu (baseline) xử lý từng khung độc lập bằng CNN 15 lớp với ngưỡng "
        f"{vn(b_cfg['detect'].get('conf', CFG['conf']))}. Có ba lần cải tiến:")
    D.p("Lần 1 thêm bước theo dõi, lớp “khác” và ảnh nền lấy từ video_01, ngưỡng chỉ chọn theo video_01. Báo nhầm giảm rất mạnh, "
        f"nhưng cả {int(lan1['video_02']['fn'])} biển của video_02 đều bị bỏ sót.")
    D.p("Lần 2 thêm lượt quét ngưỡng thấp cho biển tối, giảm trọng số của lớp “khác” khi huấn luyện để mạng bớt loại nhầm biển thật, và "
        "chọn ngưỡng bằng cả video_01 lẫn tập val GTSRB. Số biển tìm được tăng lên nhưng báo nhầm cũng tăng, chủ yếu ở bảng hiệu.")
    D.p("Lần 3 thêm ảnh bảng hiệu tự vẽ vào lớp “khác”, lấy trung bình xác suất của hai mạng và nối lại các track bị đứt.")
    D.table(["Phiên bản", "TP", "FP", "Precision", "Recall", "F1", "FPS"],
            [[lab, int(m["tp"]), int(m["fp"]), pct(m["precision"]), pct(m["recall"]), pct(m["f1"]), vn(k["fps"]["test"])]
             for lab, m, k in (("Trước cải tiến (baseline)", B, base), ("Cải tiến lần 1", L, lan1), ("Cải tiến lần 2", L2, lan2),
                                ("Cải tiến lần 3 (bản cuối)", F, fin))],
            [5, 1.2, 1.4, 2.4, 2.2, 2, 1.8], "So sánh trước và sau cải tiến, gộp video_02 và video_03")
    D.p(f"So với baseline, bản cuối giảm báo nhầm từ {int(B['fp'])} xuống {int(F['fp'])} (giảm {pct(1 - F['fp'] / B['fp'])}) trong khi "
        f"vẫn tìm được {int(F['tp'])} biển. Khi chấm điểm, kết quả của baseline cũng được gộp các khung liên tiếp thành track nên hai "
        f"bên được đếm như nhau. Tính theo khung hình, số hộp sai giảm từ {vn3(bad(B))} xuống {vn3(bad(F))}. Đổi lại, tốc độ giảm từ "
        f"{vn(base['fps']['test'])} còn {vn(fin['fps']['test'])} FPS vì phải quét ba lượt ngưỡng và chạy hai mạng.")
    D.p(f"So với lần 2, báo nhầm giảm từ {int(L2['fp'])} xuống {int(F['fp'])} và F1 tăng từ {pct(L2['f1'])} lên {pct(F['f1'])}, nhưng hệ thống tìm "
        f"được {int(F['tp'])} biển thay vì {int(L2['tp'])}: biển “Công trường” ở video_02 bị sót vì một mạng xếp nó vào “khác”. Đây là cái giá "
        "của việc lấy trung bình hai mạng. Nếu cần ưu tiên không bỏ sót thì dùng `config/thu_lan2.json`.")
    D.p("Cần lưu ý là lần 2 và lần 3 được làm sau khi đã thấy lỗi của lần trước trên video_02 và video_03; việc thêm ảnh bảng hiệu xuất phát từ "
        "chính các báo nhầm ở video_02. Tham số vẫn chọn trên video_01 và tập val, không dùng nhãn của hai video kiểm thử, nhưng hai video này "
        "không còn hoàn toàn độc lập và kết quả có thể cao hơn thực tế. Muốn kết luận chắc chắn thì phải thử trên video mới.")

    D.h("CHƯƠNG 6. PHÂN CÔNG VÀ MINH CHỨNG ĐÓNG GÓP CÁ NHÂN", 1)
    cv = thong_tin().get("phan_cong", [])
    if cv:
        m = thong_tin()["thanh_vien"][0]
        D.p(f"Đồ án do một thành viên phụ trách là {m['ten']} ({m['mssv']}). Các phần việc và minh chứng trong mã nguồn được ghi ở Bảng 9; "
            "minh chứng commit tra được trong lịch sử của kho mã nguồn ở trang bìa.")
    D.table(["Phần việc", "Công việc kỹ thuật", "Minh chứng (file code, commit, dữ liệu)"], cv or [["", "", ""]],
            [2.8, 6.2, 7], "Phân công công việc", left=(0, 1, 2), size=11, keep=False)

    D.h("CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", 1)
    D.p("Đề tài đã hoàn thành chương trình đọc video MP4, nhận dạng và theo dõi 15 loại biển báo, xuất video chú thích, CSV và ảnh bằng "
        f"chứng. Trên hai video kiểm thử, hệ thống nhận đúng {int(F['tp'])} trong {int(F['n_bien'])} biển, báo nhầm giảm "
        f"{pct(1 - F['fp'] / B['fp'])} so với cách xử lý từng khung, tốc độ {vn(fin['fps']['test'])} FPS trên CPU.")
    D.p(f"Hạn chế lớn nhất là hệ thống còn bỏ sót biển nghiêng, biển dính liền vật cùng màu, và recall theo khung hình thấp "
        f"({pct(F['frame_recall'])}). Precision {pct(F['precision'])} vẫn chưa đủ để dùng thực tế. Tập kiểm thử mới có "
        f"{int(F['n_bien'])} biển, đều quay ban ngày ở Áo, và chưa thử với biển báo Việt Nam.")
    D.p("Nếu có thêm thời gian, việc nên làm trước là mở rộng số lớp biển và lấy ảnh nền từ nhiều tuyến đường khác nhau để "
        "giảm báo nhầm. Sau đó có thể thay bước tách màu bằng một bộ phát hiện như YOLO chạy trên GPU và quay thêm video ở "
        "Việt Nam để kiểm thử.")
    D.h("TÀI LIỆU THAM KHẢO", 1)
    for r in ("[1] J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, “Man vs. computer: Benchmarking machine learning algorithms for traffic "
              "sign recognition”, Neural Networks, vol. 32, 2012.",
              "[2] C. Waghubinger (Lewenstein), “Gruenburger Ortsdurchfahrt - Video 1”, “Fahrt zum PEK Steyr 2024”, “Fahrt auf der "
              "Steyrtalstrasse in Gruenburg 1”, Wikimedia Commons, CC BY-SA 4.0. Video đã được đổi sang MP4 720p và vẽ thêm kết quả nhận dạng.",
              "[3] OpenCV, https://opencv.org", "[4] PyTorch, https://pytorch.org"):
        D.p(r, WD_ALIGN_PARAGRAPH.LEFT)
    cp = D.d.core_properties
    cp.title, cp.author, cp.last_modified_by, cp.comments = "Nhận dạng biển báo giao thông từ video", "", "", ""
    D.d.save(str(path))


def vn3(x: int) -> str:
    return f"{int(x):,}".replace(",", ".")


def code(D: Doc, lines: list[str]) -> None:
    for i, s in enumerate(lines):
        p = D.d.add_paragraph()
        r = p.add_run(s)
        r.font.name, r.font.size = "Courier New", Pt(10)
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), "Courier New")
        f = p.paragraph_format
        f.space_after, f.line_spacing, f.keep_with_next = Pt(8 if i == len(lines) - 1 else 0), 1.0, i < len(lines) - 1


def update_toc(path: Path) -> bool:
    """Nhờ Word (nếu máy có) tính số trang cho mục lục. Không có Word thì mở file rồi nhấn F9 tại mục lục."""
    ps = ("$w=New-Object -ComObject Word.Application;$w.Visible=$false;$d=$w.Documents.Open('%s');"
          "$d.TablesOfContents|%%{$_.Update()};$d.Save();$d.Close();if($w.Documents.Count -eq 0){$w.Quit()}" % path)
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=90).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main() -> None:
    fig_pipeline(FIG_DIR / "fig_video_pipeline.png")
    fig_data(FIG_DIR / "fig_video_data.jpg")
    fig_errors(FIG_DIR / "fig_video_errors.jpg")
    for k, (v, t, _) in enumerate(SHOTS, 1):
        cv2.imencode(".jpg", frame_at(OUT / f"{v}_annotated.mp4", t))[1].tofile(str(FIG_DIR / f"fig_video_out{k}.jpg"))
    out = ROOT / "report" / ("bao_cao_nop.docx" if thong_tin() else "bao_cao.docx")   # bản nộp có tên, MSSV: không lên git
    build(out)
    ok = update_toc(out)
    print(f"Đã ghi report/{out.name}" + ("" if ok else " (chưa cập nhật được mục lục: mở bằng Word, nhấn F9)"))


if __name__ == "__main__":
    main()
