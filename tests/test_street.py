"""Test prep_street.py trên thư mục tạm (không đụng data/street thật)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prep_street as ps  # noqa: E402
from b1_data import read_rgb, write_rgb  # noqa: E402


def make_img(path, w, h):
    img = np.full((h, w, 3), 200, np.uint8)
    img[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = (220, 30, 10)   # một mảng đỏ như biển
    write_rgb(path, img)


def set_labels(d, mapping):
    df = ps.load_labels(d)
    for name, ids in mapping.items():
        df.loc[df.original == name, "sign_ids"] = ids
    ps.save_labels(df, d)


def status(df, name):
    return df.loc[df.original == name].iloc[0]


def test_scale_down_keeps_ratio_and_never_upscales():
    big = np.zeros((3000, 4000, 3), np.uint8)
    assert ps.scale_down(big, 1024).shape == (768, 1024, 3)
    small = np.zeros((300, 200, 3), np.uint8)
    assert ps.scale_down(small, 1024).shape == (300, 200, 3)


def test_parse_sign_ids():
    assert ps.parse_sign_ids("2") == ([2], 0, None)
    assert ps.parse_sign_ids("14; 17") == ([14, 17], 0, None)
    assert ps.parse_sign_ids("2;x") == ([2], 1, None)
    assert ps.parse_sign_ids("")[2] == "chưa gán nhãn"
    assert ps.parse_sign_ids("x")[2] == "không có biển nào thuộc 15 lớp"
    assert "27" in ps.parse_sign_ids("27")[2]          # người đi bộ: không thuộc 15 lớp
    assert ps.parse_sign_ids("abc")[2] is not None


def test_first_run_only_registers(tmp_path):
    make_img(tmp_path / "IMG_1.jpg", 800, 600)
    (tmp_path / "README.md").write_text("x")
    df = ps.process(tmp_path)
    assert list(df.original) == ["IMG_1.jpg"]
    assert status(df, "IMG_1.jpg").status == "cho_gan_nhan"
    assert (tmp_path / "IMG_1.jpg").exists()             # chưa đổi tên gì
    assert (tmp_path / "labels.csv").exists()


def test_full_flow_rename_scale_reject(tmp_path):
    make_img(tmp_path / "b.png", 4000, 3000)       # hợp lệ, cần thu nhỏ
    make_img(tmp_path / "a ảnh.jpg", 700, 900)     # hợp lệ, tên Unicode có dấu cách
    make_img(tmp_path / "c.jpg", 800, 600)         # chỉ biển ngoài 15 lớp
    make_img(tmp_path / "d.jpg", 150, 150)         # quá nhỏ
    make_img(tmp_path / "e.jpg", 800, 600)         # id sai
    (tmp_path / "f.jpg").write_bytes(b"not an image")
    ps.process(tmp_path)
    set_labels(tmp_path, {"b.png": "2;x", "a ảnh.jpg": "14", "c.jpg": "x",
                          "d.jpg": "2", "e.jpg": "27", "f.jpg": "2"})
    df = ps.process(tmp_path)

    a, b = status(df, "a ảnh.jpg"), status(df, "b.png")
    assert (a.status, a.new_name) == ("da_duyet", "street_01.jpg")   # đánh số theo tên gốc
    assert (b.status, b.new_name) == ("da_duyet", "street_02.jpg")
    assert read_rgb(tmp_path / "street_02.jpg").shape == (768, 1024, 3)
    assert read_rgb(tmp_path / "street_01.jpg").shape == (900, 700, 3)
    assert "ngoài 15 lớp" in b.warning and "STOP" in a.classes
    assert (tmp_path / "original" / "b.png").exists() and not (tmp_path / "b.png").exists()

    for n in ("c.jpg", "d.jpg", "e.jpg", "f.jpg"):
        assert status(df, n).status == "khong_hop_le", n
        assert (tmp_path / n).exists(), n                 # không hợp lệ -> giữ nguyên chỗ
    assert "quá nhỏ" in status(df, "d.jpg").reason
    assert "không đọc được" in status(df, "f.jpg").reason


def test_rerun_is_idempotent_and_numbering_continues(tmp_path):
    make_img(tmp_path / "a.jpg", 800, 600)
    ps.process(tmp_path)
    set_labels(tmp_path, {"a.jpg": "2"})
    ps.process(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    ps.process(tmp_path)                                  # chạy lại: không đổi gì
    assert sorted(p.name for p in tmp_path.iterdir()) == before

    make_img(tmp_path / "z.jpg", 800, 600)                # ảnh thêm sau
    ps.process(tmp_path)
    set_labels(tmp_path, {"z.jpg": "38"})
    df = ps.process(tmp_path)
    assert status(df, "z.jpg").new_name == "street_02.jpg"


def test_fix_label_then_accept(tmp_path):
    make_img(tmp_path / "a.jpg", 800, 600)
    ps.process(tmp_path)
    set_labels(tmp_path, {"a.jpg": "99"})
    assert status(ps.process(tmp_path), "a.jpg").status == "khong_hop_le"
    set_labels(tmp_path, {"a.jpg": "17"})
    assert status(ps.process(tmp_path), "a.jpg").status == "da_duyet"


def test_dry_run_writes_nothing(tmp_path):
    make_img(tmp_path / "a.jpg", 800, 600)
    ps.process(tmp_path)
    set_labels(tmp_path, {"a.jpg": "2"})
    df = ps.process(tmp_path, dry_run=True)
    assert status(df, "a.jpg").status == "da_duyet"
    assert (tmp_path / "a.jpg").exists() and not (tmp_path / "street_01.jpg").exists()
    assert pd.read_csv(tmp_path / "labels.csv", dtype=str, keep_default_na=False,
                       encoding="utf-8-sig").sign_ids.iloc[0] == "2"
