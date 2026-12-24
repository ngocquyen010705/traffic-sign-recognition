"""Chuẩn bị ảnh đường phố (dành cho Ngày 6): kiểm tra -> scale -> đổi tên street_01, 02, ...

QUY TRÌNH 2 LẦN CHẠY
  1) Chép ảnh mới vào data/street/ rồi chạy:
         python src/prep_street.py
     -> ảnh mới được thêm vào data/street/labels.csv với trạng thái "cho_gan_nhan".
  2) Mở labels.csv (Excel được), điền cột `sign_ids` = id GTSRB của các biển trong ảnh:
         2          một biển Tốc độ 50
         14;17      STOP và Cấm đi ngược chiều
         2;x        Tốc độ 50 + một biển KHÔNG thuộc 15 lớp (vẫn hợp lệ, có ghi chú)
         x          không có biển nào thuộc 15 lớp  -> KHÔNG HỢP LỆ
     Xem bảng id:  python src/prep_street.py --classes
  3) Chạy lại. Ảnh nào qua hết kiểm tra thì:
       - thu nhỏ để cạnh dài <= 1024 px (KHÔNG phóng to ảnh nhỏ: phóng to không thêm thông tin),
       - lưu thành street_NN.jpg (đánh số tiếp theo số lớn nhất đang có),
       - ảnh gốc chuyển sang data/street/original/ (không xóa, không sửa).
     Ảnh không hợp lệ được giữ nguyên chỗ cũ và báo lý do; sửa nhãn rồi chạy lại.

Chạy lại bao nhiêu lần cũng được: ảnh đã duyệt sẽ không bị xử lý lại.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b1_data import CLASSES, ROOT, read_rgb, write_rgb  # noqa: E402
from b2_color import blue_mask, mask_ratio, red_mask  # noqa: E402

STREET_DIR = ROOT / "data" / "street"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DONE_RE = re.compile(r"^street_(\d+)\.jpg$", re.IGNORECASE)

LONG_SIDE = 1024     # cạnh dài tối đa sau khi scale
MIN_SIDE = 200       # cạnh ngắn < 200 px -> loại (quá nhỏ để phát hiện biển)
WARN_SIDE = 600      # cạnh ngắn < 600 px -> hợp lệ nhưng cảnh báo
MIN_COLOR = 0.005    # < 0,5% pixel đỏ/xanh -> cảnh báo "không thấy màu biển"

COLS = ["original", "sign_ids", "note", "classes", "status", "reason", "warning", "new_name",
        "orig_w", "orig_h", "w", "h", "red_pct", "blue_pct"]


def scale_down(img: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    """Thu nhỏ giữ tỉ lệ để max(h, w) <= long_side. Ảnh đã nhỏ hơn thì giữ nguyên."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def parse_sign_ids(text: str) -> tuple[list[int], int, str | None]:
    """'2;x' -> ([2], 1, None). Trả (id hợp lệ, số biển ngoài 15 lớp, lỗi hoặc None)."""
    tokens = [t.strip().lower() for t in re.split(r"[;,\s]+", str(text)) if t.strip()]
    if not tokens:
        return [], 0, "chưa gán nhãn"
    ids, n_out, bad = [], 0, []
    for t in tokens:
        if t == "x":
            n_out += 1
        elif t.isdigit() and int(t) in CLASSES:
            ids.append(int(t))
        else:
            bad.append(t)
    if bad:
        return ids, n_out, (f"id {', '.join(bad)} không thuộc 15 lớp "
                            f"(hợp lệ: {sorted(CLASSES)}); biển ngoài 15 lớp hãy ghi 'x'")
    if not ids:
        return ids, n_out, "không có biển nào thuộc 15 lớp"
    return ids, n_out, None


def load_labels(street_dir: Path) -> pd.DataFrame:
    p = street_dir / "labels.csv"
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in COLS:
        if c not in df:
            df[c] = ""
    return df[COLS]


def save_labels(df: pd.DataFrame, street_dir: Path) -> None:
    # utf-8-sig để Excel hiển thị đúng tiếng Việt
    df.to_csv(street_dir / "labels.csv", index=False, encoding="utf-8-sig")


def next_number(street_dir: Path) -> int:
    nums = [int(m.group(1)) for f in street_dir.iterdir() if (m := DONE_RE.match(f.name))]
    return max(nums, default=0) + 1


def process(street_dir: Path = STREET_DIR, long_side: int = LONG_SIDE,
            min_side: int = MIN_SIDE, dry_run: bool = False) -> pd.DataFrame:
    street_dir = Path(street_dir)
    orig_dir = street_dir / "original"
    df = load_labels(street_dir)

    # 1) ảnh mới -> thêm dòng
    known = set(df["original"])
    new = sorted(f.name for f in street_dir.iterdir()
                 if f.is_file() and f.suffix.lower() in IMG_EXT
                 and not DONE_RE.match(f.name) and f.name not in known)
    if new:
        df = pd.concat([df, pd.DataFrame([{**{c: "" for c in COLS}, "original": n,
                                           "status": "cho_gan_nhan"} for n in new])],
                       ignore_index=True)
    df = df.astype(object)   # pandas 3: cột chuỗi không nhận số -> dùng object

    # 2) kiểm tra + xử lý từng ảnh chưa duyệt (theo thứ tự tên gốc -> đánh số ổn định)
    n_next = next_number(street_dir)
    for i in df.sort_values("original").index:
        r = df.loc[i]
        if r["status"] == "da_duyet":
            continue
        src = street_dir / r["original"]
        if not src.exists():
            df.loc[i, ["status", "reason"]] = ["khong_hop_le", "không tìm thấy file"]
            continue
        try:
            img = read_rgb(src)
        except IOError:
            df.loc[i, ["status", "reason"]] = ["khong_hop_le", "không đọc được ảnh (file hỏng?)"]
            continue
        h, w = img.shape[:2]
        red, blue = mask_ratio(red_mask(img)), mask_ratio(blue_mask(img))
        df.loc[i, ["orig_w", "orig_h", "red_pct", "blue_pct"]] = \
            [w, h, f"{100 * red:.1f}", f"{100 * blue:.1f}"]

        warn = []
        if min(h, w) < WARN_SIDE:
            warn.append(f"ảnh nhỏ ({w}x{h}), nên dùng ảnh gốc điện thoại")
        if max(red, blue) < MIN_COLOR:
            warn.append("gần như không có vùng đỏ/xanh của biển")

        if min(h, w) < min_side:
            df.loc[i, ["status", "reason", "warning"]] = \
                ["khong_hop_le", f"quá nhỏ: cạnh ngắn {min(h, w)} < {min_side} px", "; ".join(warn)]
            continue
        ids, n_out, err = parse_sign_ids(r["sign_ids"])
        if err == "chưa gán nhãn":
            df.loc[i, ["status", "reason", "warning"]] = ["cho_gan_nhan", err, "; ".join(warn)]
            continue
        if err:
            df.loc[i, ["status", "reason", "warning"]] = ["khong_hop_le", err, "; ".join(warn)]
            continue
        if n_out:
            warn.append(f"có {n_out} biển ngoài 15 lớp (sẽ bị phân loại sai — dùng để phân tích lỗi)")

        # 3) hợp lệ -> scale, lưu street_NN.jpg, cất ảnh gốc
        new_name = f"street_{n_next:02d}.jpg"
        out = scale_down(img, long_side)
        if not dry_run:
            orig_dir.mkdir(exist_ok=True)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            buf.tofile(str(street_dir / new_name))
            shutil.move(str(src), str(orig_dir / r["original"]))
        df.loc[i, ["status", "reason", "warning", "new_name", "w", "h", "classes"]] = \
            ["da_duyet", "", "; ".join(warn), new_name, out.shape[1], out.shape[0],
             " + ".join(CLASSES[c][0] for c in ids)]
        n_next += 1

    if not dry_run:
        save_labels(df, street_dir)
    return df


def report(df: pd.DataFrame) -> None:
    names = {"da_duyet": "ĐÃ DUYỆT", "khong_hop_le": "KHÔNG HỢP LỆ", "cho_gan_nhan": "CHỜ GÁN NHÃN"}
    for st in ("da_duyet", "khong_hop_le", "cho_gan_nhan"):
        g = df[df["status"] == st]
        print(f"\n=== {names[st]}: {len(g)} ảnh ===")
        for _, r in g.iterrows():
            line = f"  {r['original']}"
            if st == "da_duyet":
                line += f"  ->  {r['new_name']} ({r['w']}x{r['h']})  [{r['classes']}]"
            else:
                line += f"  —  {r['reason']}"
            print(line)
            if r["warning"]:
                print(f"      ⚠ {r['warning']}")
    ok = (df["status"] == "da_duyet").sum()
    print(f"\nTổng: {ok} ảnh hợp lệ (kế hoạch cần 8–12).")


def print_classes() -> None:
    print("id GTSRB dùng cho cột sign_ids (biển ngoài danh sách -> ghi 'x'):")
    for cid, (name, group) in sorted(CLASSES.items()):
        print(f"  {cid:>2}  {name:22s} {group}")


def make_contact_sheet(street_dir: Path, out_png: Path) -> None:
    """Ghép các ảnh đã duyệt thành 1 hình cho báo cáo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load_labels(street_dir)
    df = df[df["status"] == "da_duyet"].sort_values("new_name")
    if df.empty:
        return
    n = len(df)
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, df.iterrows()):
        ax.imshow(read_rgb(street_dir / r["new_name"]))
        ax.set_title(f"{r['new_name']}\n{r['classes']}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", action="store_true", help="in bảng id 15 lớp rồi thoát")
    ap.add_argument("--dry-run", action="store_true", help="chỉ kiểm tra, không ghi/đổi tên gì")
    ap.add_argument("--long-side", type=int, default=LONG_SIDE)
    ap.add_argument("--min-side", type=int, default=MIN_SIDE)
    a = ap.parse_args()
    if a.classes:
        print_classes()
        return
    df = process(STREET_DIR, a.long_side, a.min_side, a.dry_run)
    report(df)
    if not a.dry_run:
        make_contact_sheet(STREET_DIR, ROOT / "results" / "figures" / "fig_street.png")


if __name__ == "__main__":
    main()
