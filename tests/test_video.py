"""Test module video: cấu hình, theo dõi, bỏ phiếu, đánh giá, xử lý lỗi, chạy trọn trên video tổng hợp."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import video as V  # noqa: E402
import video_eval as E  # noqa: E402
from b1_data import ROOT  # noqa: E402
from detect import CFG, candidates  # noqa: E402


def prob(lab, p=0.95):
    q = np.full(16, (1 - p) / 15, np.float32)
    q[lab] = p
    return q


def det(x, y, s=40, lab=6, p=0.95):
    return {"box": (x, y, x + s - 1, y + s - 1), "prob": prob(lab, p), "score": p, "color": "red"}


def cfg(**track):
    c = V.load_config(None)
    c["detect"] = {"conf": 0.8}
    c["track"].update(track)
    return c


class FakeClf:
    """Trả lớp 6 (Nhường đường) cho mọi ảnh cắt."""

    def __call__(self, crops):
        return np.stack([prob(6) for _ in crops]) if crops else np.zeros((0, 16), np.float32)


# ------------------------------------------------------------- cấu hình
@pytest.mark.parametrize("name", ["config.json", "baseline.json", "thu_lan1.json", "thu_lan2.json"])
def test_config_files_load(name):
    c = V.load_config(ROOT / "config" / name)
    assert set(c) == {"model", "roi", "detect", "extra_passes", "track"}


@pytest.mark.parametrize("bad", [{"rio": [0, 0, 1, 1]}, {"roi": [0.5, 0, 0.2, 1]}, {"track": {"minhits": 3}},
                                 {"detect": {"abc": 1}}, {"extra_passes": [{"abc": 1}]}])
def test_config_rejects_bad(tmp_path, bad):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        V.load_config(p)


def test_time_parameters_follow_fps():
    c = cfg(min_hits=12, max_age=8)
    assert V.scale_to_fps(c, 50.0)["track"]["min_hits"] == 24 and V.scale_to_fps(c, 25.0)["track"] == c["track"]


def test_missing_and_broken_video(tmp_path, capsys):
    with pytest.raises(FileNotFoundError):
        V.frames_of(tmp_path / "khong_co.mp4")
    b = tmp_path / "hong.mp4"
    b.write_bytes(b"day khong phai video")
    with pytest.raises(ValueError):
        V.frames_of(b)
    assert V.main(["--input", "x.mp4", "--config", str(tmp_path / "no.json")]) == 1
    assert "LỖI" in capsys.readouterr().err


# ------------------------------------------------------------- theo dõi + bỏ phiếu
def test_track_keeps_id_when_moving_and_growing():
    tr = V.Tracker(cfg()["track"])
    ids = {tr.step(i, [det(100 + 12 * i, 100 - 3 * i, 30 + i)])[0][0].id for i in range(25)}
    assert ids == {1}


def test_track_survives_short_gap_but_not_long():
    tr = V.Tracker(cfg(max_age=5)["track"])
    for i in range(6):
        tr.step(i, [det(100 + 5 * i, 100)])
    assert tr.step(10, [det(150, 100)])[0][0].id == 1
    assert tr.step(30, [det(250, 100)])[0][0].id == 2


def test_two_signs_do_not_swap():
    tr = V.Tracker(cfg()["track"])
    for i in range(10):
        a = {t.id: d["box"][0] for t, d in tr.step(i, [det(100 + i, 100), det(300 - i, 100)][:: 1 if i % 2 else -1])}
    assert sorted(a.values()) == [109, 291] and len(tr.tracks) == 2


def test_min_hits_and_voting():
    c, tr = cfg(min_hits=4), None
    tr = V.Tracker(c["track"])
    # khung 2 bị nhận sai lớp: bỏ phiếu giữ lớp đúng, và chưa công bố trước khung thứ 4
    labs = [6, 6, 1, 6, 6, 6, 6, 6, 6, 6]
    out = [V.published(i, [det(100, 100, lab=k)], tr, c) for i, k in enumerate(labs)]
    assert [len(o) for o in out[:3]] == [0, 0, 0]
    pub = [o[0]["class_id"] for o in out if o]
    assert pub and set(pub) == {13}


def test_other_class_never_published():
    c = cfg(min_hits=1)
    tr = V.Tracker(c["track"])
    assert all(not V.published(i, [det(50, 50, lab=15)], tr, c) for i in range(10))


def test_baseline_mode_decides_per_frame():
    c = cfg(enabled=False)
    out = V.published(0, [det(100, 100, lab=1)], V.Tracker(c["track"]), c)
    assert [o["class_id"] for o in out] == [1]


@pytest.mark.parametrize("gap,n_id", [(0, 2), (25, 1)])
def test_stitch_reuses_id_after_gap(gap, n_id):
    c = cfg(min_hits=2, max_age=3, stitch_gap=gap)
    tr, ids = V.Tracker(c["track"]), set()
    for i in range(40):
        if not 15 <= i < 25:                                   # mất dấu 10 khung > max_age
            ids |= {p["track_id"] for p in V.published(i, [det(100, 100)], tr, c)}
    assert len(ids) == n_id


def test_stitch_keeps_other_class_and_far_sign_separate():
    c = cfg(min_hits=1, max_age=3, stitch_gap=25)
    tr = V.Tracker(c["track"])
    a = V.published(0, [det(100, 100, lab=6)], tr, c)[0]["track_id"]
    b = V.published(10, [det(100, 100, lab=1), det(600, 100, lab=6)], tr, c)
    assert len(b) == 2 and a not in {p["track_id"] for p in b}


def test_pairs_match_direct_formula():
    """Bảng điểm tính bằng ma trận phải cho đúng thứ tự như tính từng cặp theo định nghĩa."""
    from detect import iou
    rng, c = np.random.default_rng(3), cfg()["track"]
    boxes = lambda n: np.c_[(q := rng.integers(0, 200, (n, 2))), q + rng.integers(15, 60, (n, 2))]
    A, B, ref = boxes(12), boxes(15), []
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            (ax, ay, sa), (bx, by, sb) = V.center_size(a), V.center_size(b)
            o, d = iou(a, b), np.hypot(ax - bx, ay - by) / max(sa, sb)
            if max(sa, sb) / min(sa, sb) <= c["size_ratio_max"] and (o >= c["iou_min"] or d <= c["dist_max"]):
                ref.append((o + 1 / (1 + d), i, j))
    assert ref and V.Tracker(c)._pairs(A.astype(float), B.astype(float)) == [(i, j) for _, i, j in sorted(ref, reverse=True)]


def test_ensemble_averages_and_rejects_15_class_model():
    from detect import Classifier, Ensemble
    x = [np.random.default_rng(0).integers(0, 255, (60, 60, 3), np.uint8)]
    names = ["video_lan1", "video_lan2"]
    assert np.allclose(Ensemble(names)(x), np.mean([Classifier(n)(x) for n in names], axis=0), atol=1e-5)
    with pytest.raises(ValueError):
        Ensemble(["fc", "video"])


def test_signboard_images_shape_and_variety():
    from b6_video import signboard_images
    X = signboard_images(40, np.random.default_rng(0))
    assert X.shape == (40, 48, 48, 3) and X.dtype == np.uint8
    assert len(np.unique(X.reshape(40, -1), axis=0)) == 40


# ------------------------------------------------------------- ứng viên: bản quét nhanh = định nghĩa gốc
def test_candidate_boxes_are_tight():
    im = np.full((300, 400, 3), 120, np.uint8)
    cv2.circle(im, (100, 100), 30, (220, 20, 20), -1)
    cv2.circle(im, (300, 200), 20, (20, 60, 220), -1)
    cs, _ = candidates(im, {**CFG, "min_area_frac": 0.0, "kernel": 1, "join": 1, "equalize_v": False})
    got = sorted((c["color"], c["box"]) for c in cs)
    assert got == [("blue", (280, 180, 320, 220)), ("red", (70, 70, 130, 130))]


def test_extra_pass_merges_duplicates_and_known_sign_beats_other():
    im = np.full((300, 400, 3), 120, np.uint8)
    cv2.circle(im, (100, 100), 30, (220, 20, 20), -1)
    c = cfg()
    c["detect"].update(min_area_frac=0.0, kernel=1, equalize_v=False)
    c["extra_passes"] = [{"s_min": 100}, {"join": 0}]
    assert len(V.frame_candidates(im, c)) == 1
    assert len(V.detect_frame(im, FakeClf(), c)) == 1


def test_led_style_inverts_grey_keeps_red():
    from b6_video import led_style
    im = np.zeros((1, 48, 48, 3), np.uint8)
    im[:] = 230                                            # nền trắng
    im[0, :6] = (200, 20, 20)                              # viền đỏ
    out = led_style(im, np.random.default_rng(0))[0]
    assert out[30, 30].max() < 60 and out[2, 2, 0] > 150


# ------------------------------------------------------------- đánh giá
GT = [{"id": "A", "class_id": 13, "start": 0.0, "end": 2.0, "note": "", "max_size": 40.0, "t": np.array([0.0, 2.0]),
       "xyz": np.array([[100.0, 100, 40], [200, 100, 40]])},
      {"id": "B", "class_id": 14, "start": 0.0, "end": 1.0, "note": "", "max_size": 12.0, "t": np.array([0.0]),
       "xyz": np.array([[500.0, 100, 12]])}]


def rows(tid, cid, x, f0, f1, v=5):
    return [[f, f / 10, tid, cid, "", 0.9, x + v * (f - f0) - 20, 80, x + v * (f - f0) + 20, 120] for f in range(f0, f1)]


def frame(*r):
    return pd.DataFrame(sum(r, []), columns=V.CSV_COLS)


def test_gt_interpolation():
    assert E.gt_at(GT[0], 1.0) == (150.0, 100.0, 40.0)


def test_eval_tp_fp_dup():
    m, ev, tr = E.evaluate(frame(rows(1, 13, 100, 0, 10), rows(2, 13, 160, 12, 20), rows(3, 14, 100, 0, 5)), GT, 10)
    assert (m["n_bien"], m["tp"], m["fp"], m["fn"]) == (1, 1, 2, 0)      # B quá nhỏ: không tính
    assert dict(zip(tr["track_id"], tr["ket_qua"])) == {1: "đúng", 2: "trùng", 3: "sai"}


def test_eval_empty_prediction():
    m, *_ = E.evaluate(frame([]), GT, 10)
    assert (m["tp"], m["fp"], m["fn"], m["frame_recall"]) == (0, 0, 1, 0.0)


def test_pooled_adds_counts():
    a = dict(n_bien=1, tp=1, fp=0, fn=0, khung_dung=1, khung_cong_bo=1, khung_can=1, khung_bat_duoc=1)
    b = dict(n_bien=3, tp=0, fp=1, fn=3, khung_dung=0, khung_cong_bo=1, khung_can=3, khung_bat_duoc=0)
    p = E.pooled([a, b])
    assert p["precision"] == 0.5 and p["recall"] == 0.25


def test_gt_file_is_consistent():
    gt = E.load_gt()
    assert set(gt) == {"video_01", "video_02", "video_03"}
    for e in sum(gt.values(), []):
        assert e["start"] - 0.05 <= e["t"][0] and e["t"][-1] <= e["end"] + 0.05 and (e["xyz"][:, 2] > 0).all(), e["id"]


# ------------------------------------------------------------- trọn pipeline
def test_process_video_end_to_end(tmp_path):
    src = tmp_path / "thu.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(20):
        f = np.full((240, 320, 3), 128, np.uint8)
        cv2.circle(f, (80 + 4 * i, 100), 22, (20, 20, 220), -1)
        w.write(f)
    w.release()
    c = cfg(min_hits=3)
    c["detect"].update(min_area_frac=0.0, kernel=1, equalize_v=False)
    s = V.process_video(src, c, FakeClf(), tmp_path / "out")
    assert s["frames"] == 20 and s["n_events"] == 1 and s["algo_fps"] > 0
    d = pd.read_csv(tmp_path / "out" / "thu_detections.csv", encoding="utf-8-sig")
    assert list(d.columns) == V.CSV_COLS and d["frame"].tolist() == list(range(2, 20))
    ev = pd.read_csv(tmp_path / "out" / "thu_events.csv", encoding="utf-8-sig")
    assert (tmp_path / "out" / ev["evidence"][0]).exists()
    assert V.frames_of(tmp_path / "out" / "thu_annotated.mp4")[0][3] == 20
