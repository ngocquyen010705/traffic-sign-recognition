"""Test Ngày 6: IoU/NMS, cắt vùng, tìm ứng viên trên cảnh tổng hợp, từ chối lớp 'khác', bảng kết quả."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import b1_data as b1          # noqa: E402
import b2_color as b2         # noqa: E402
import detect as D            # noqa: E402

T = b1.TAB_DIR
RED, BLUE = (220, 30, 30), (30, 60, 200)


def scene():
    """Nền xám 400×400: vòng đỏ (biển cấm), đĩa xanh, tam giác đỏ rỗng, cột sơn đỏ hình chữ nhật."""
    im = np.full((400, 400, 3), 128, np.uint8)
    cv2.circle(im, (90, 90), 50, RED, 10)                                   # nét dày 10 -> bbox (35,35)-(145,145)
    cv2.circle(im, (300, 90), 45, BLUE, -1)                                 # bbox (255,45)-(345,135)
    tri = np.array([[90, 220], [40, 320], [140, 320]], np.int32)
    cv2.polylines(im, [tri], True, RED, 10)
    cv2.rectangle(im, (280, 200), (320, 380), RED, -1)                     # cột: extent ≈ 1 -> loại
    return im


def test_iou_and_nms():
    assert D.iou((0, 0, 9, 9), (0, 0, 9, 9)) == 1
    assert D.iou((0, 0, 9, 9), (10, 10, 19, 19)) == 0
    assert D.iou((0, 0, 9, 9), (5, 0, 14, 9)) == pytest.approx(50 / 150)
    dets = [{"box": (0, 0, 9, 9), "score": 0.9}, {"box": (1, 1, 10, 10), "score": 0.95}, {"box": (50, 50, 60, 60), "score": 0.5}]
    keep = D.nms(dets, 0.3)
    assert [d["score"] for d in keep] == [0.95, 0.5]


def test_square_crop():
    im = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)
    c = D.square_crop(im, (10, 20, 29, 59), 0.0)                           # 20×40 -> vuông 40
    assert c.shape == (40, 40, 3)
    assert D.square_crop(im, (0, 0, 19, 19), 0.1).shape == (24, 24, 3)     # ra ngoài ảnh -> phản xạ
    assert D.square_crop(im, (10, 10, 29, 29), -0.1).shape == (16, 16, 3)


def test_color_masks_day1_equals_b2():
    im = np.random.default_rng(0).integers(0, 256, (60, 60, 3), dtype=np.uint8)
    m = D.color_masks(im, D.CFG_DAY1)
    assert np.array_equal(m["red"], b2.red_mask(im)) and np.array_equal(m["blue"], b2.blue_mask(im))


@pytest.mark.parametrize("cfg", [D.CFG, D.CFG_DAY1])
def test_candidates_synthetic_scene(cfg):
    c, info = D.candidates(scene(), cfg)
    boxes = {d["color"]: [] for d in c}
    for d in c:
        boxes[d["color"]].append(d["box"])
    assert max(D.iou(b, (35, 35, 145, 145)) for b in boxes["red"]) > 0.85          # vòng đỏ
    assert max(D.iou(b, (255, 45, 345, 135)) for b in boxes["blue"]) > 0.85        # đĩa xanh
    assert max(D.iou(b, (35, 215, 145, 325)) for b in boxes["red"]) > 0.75         # tam giác
    assert all(D.iou(b, (280, 200, 320, 380)) < 0.3 for b in boxes["red"])         # cột bị loại
    assert info["rejected"]["aspect"] + info["rejected"]["extent"] >= 1


def test_extent_values():
    tri = [d for d in D.candidates(scene())[0] if d["box"][1] > 200 and d["box"][0] < 200][0]
    circ = [d for d in D.candidates(scene())[0] if d["color"] == "blue"][0]
    assert 0.4 < tri["extent"] < 0.6 and 0.72 < circ["extent"] < 0.85


def test_join_reconnects_broken_ring():
    im = np.full((200, 200, 3), 128, np.uint8)
    cv2.ellipse(im, (100, 100), (50, 50), 0, 10, 170, RED, 8)
    cv2.ellipse(im, (100, 100), (50, 50), 0, 172, 352, RED, 8)              # khe hở 2° ≈ 2 px
    cv2.ellipse(im, (100, 100), (50, 50), 0, 354, 368, RED, 8)
    gt = (46, 46, 154, 154)
    no_join = D.candidates(im, {**D.CFG, "join": 0, "equalize_v": False})[0]
    joined = D.candidates(im, {**D.CFG, "equalize_v": False})[0]
    assert max(D.iou(d["box"], gt) for d in joined) > 0.85
    assert len(joined) <= len(no_join)


def test_image_level_and_consistency():
    assert D.image_level({1, 2}, {2, 3}) == {"tp": 1, "fp": 1, "fn": 1}
    assert D.image_level(set(), set()) == {"tp": 0, "fp": 0, "fn": 0}
    assert D.consistent({"class_id": 38, "color": "blue"}, D.CFG)
    assert not D.consistent({"class_id": 38, "color": "red"}, D.CFG)
    assert D.consistent({"class_id": 14, "color": "red"}, D.CFG)


class FakeClf:
    """Bộ phân loại giả: trả xác suất cố định."""
    def __init__(self, label, n=16, p=0.99):
        self.label, self.n, self.p = label, n, p

    def __call__(self, crops):
        P = np.full((len(crops), self.n), (1 - self.p) / (self.n - 1), np.float32)
        P[:, self.label] = self.p
        return P


def test_other_class_is_rejected_and_conf_threshold():
    im = scene()
    assert D.detect(im, FakeClf(15))[0] == []                               # lớp 'khác' -> từ chối hết
    keep = D.detect(im, FakeClf(7, n=15))[0]                                # nhãn 7 = STOP
    assert keep and all(d["class_id"] == 14 for d in keep)
    assert D.detect(im, FakeClf(7, n=15, p=0.5))[0] == []                   # dưới ngưỡng 0.9


@pytest.mark.skipif(not (T / "detect_ablation.csv").exists(), reason="chưa chạy src/detect.py")
def test_day6_tables():
    g = pd.read_csv(T / "detect_gtsrb.csv").set_index("group")
    assert g.loc["ALL", "n"] == 1536 and g.loc["ALL", "cand_recall_iou50"] > 0.85
    ab = pd.read_csv(T / "detect_ablation.csv")
    assert ab["gtsrb_test_cand_recall"].iloc[1] > ab["gtsrb_test_cand_recall"].iloc[0]   # chỉnh > thô
    tv = pd.read_csv(T / "detect_tuning_val.csv")
    assert tv["val_cand_recall_iou50"].max() > tv["val_cand_recall_iou50"].iloc[0]
    st = pd.read_csv(T / "detect_street.csv")
    assert len(st) >= 6
    for f in ("fig_detect_street.png", "fig_detect_pipeline.png"):
        assert (b1.FIG_DIR / f).exists(), f


@pytest.mark.skipif(not (T / "openset.csv").exists(), reason="chưa chạy src/b6_openset.py")
def test_openset_table():
    o = pd.read_csv(T / "openset.csv")
    open16 = o[o["model"].str.contains("open16")].iloc[0]
    assert open16["other_test_rejected"] > 0.5 and open16["test15_acc"] > 0.9
