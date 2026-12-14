"""ByteTrack + TrackEval wrapper (Phase 5, step 3). Synthetic tracks, CPU."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from perception.track.bytetrack import IOU_ONLY, ByteTracker, TrackerConfig, iou_matrix, track_video


def _run(cfg, frames):
    """frames: list of lists of (box, score, label) -> list of {track_id: box} per frame."""
    tr, out = ByteTracker(cfg), []
    for dets in frames:
        b = np.array([d[0] for d in dets], float).reshape(-1, 4)
        s = np.array([d[1] for d in dets], float)
        lab = np.array([d[2] for d in dets], int)
        out.append({tid: (lab_, box) for tid, lab_, box, _, _ in tr.update(b, s, lab)})
    return out


def _box(x, y=100, w=60, h=40):
    return [x, y, x + w, y + h]


def test_iou_matrix():
    m = iou_matrix(np.array([[0, 0, 10, 10]], float), np.array([[0, 0, 10, 10], [5, 0, 15, 10],
                                                                 [20, 20, 30, 30]], float))
    assert m[0, 0] == 1 and m[0, 1] == pytest.approx(1 / 3) and m[0, 2] == 0
    assert iou_matrix(np.zeros((0, 4)), np.zeros((2, 4))).shape == (0, 2)


@pytest.mark.parametrize("cfg", [TrackerConfig(), IOU_ONLY])
def test_one_moving_object_keeps_its_id(cfg):
    out = _run(cfg, [[(_box(10 + 8 * f), 0.9, 1)] for f in range(20)])
    ids = {tid for frame in out for tid in frame}
    assert len(ids) == 1 and all(len(f) == 1 for f in out)   # frame 0 shown (first frame)
    np.testing.assert_allclose(out[5][next(iter(ids))][1], _box(50))   # output = detection box


def test_two_objects_and_classes_are_separate():
    frames = [[(_box(10 + 5 * f), 0.9, 1), (_box(300 - 5 * f), 0.9, 1), (_box(10 + 5 * f), 0.9, 4)]
              for f in range(10)]
    out = _run(TrackerConfig(), frames)
    assert all(len(f) == 3 for f in out)
    assert len({tid for f in out for tid in f}) == 3
    labels = {lab for f in out for lab, _ in f.values()}
    assert labels == {1, 4}


def test_low_score_boxes_continue_tracks_only_in_bytetrack():
    scores = [0.9] * 5 + [0.3] * 3 + [0.9] * 5
    frames = [[(_box(10 + 5 * f), s, 1)] for f, s in enumerate(scores)]
    byte = _run(TrackerConfig(), frames)
    iou = _run(IOU_ONLY, frames)
    assert all(len(f) == 1 for f in byte) and len({t for f in byte for t in f}) == 1
    assert [len(f) for f in iou[5:8]] == [0, 0, 0]           # low boxes not used
    assert len(iou[8]) == 1                                    # lost track found again


def test_low_score_box_never_starts_a_track():
    out = _run(TrackerConfig(), [[(_box(10), 0.3, 1)] for _ in range(5)])
    assert all(len(f) == 0 for f in out)
    # high but below track_thresh + margin: no new track either
    out = _run(TrackerConfig(), [[]] + [[(_box(10), 0.55, 1)] for _ in range(5)])
    assert all(len(f) == 0 for f in out)


def test_new_track_needs_a_second_frame_and_gap_past_buffer_gives_new_id():
    cfg = TrackerConfig(track_buffer=2)
    frames = [[]] + [[(_box(10), 0.9, 1)]] * 3 + [[]] * 4 + [[(_box(10), 0.9, 1)]] * 3
    out = _run(cfg, frames)
    assert len(out[1]) == 0 and len(out[2]) == 1               # confirmed on its 2nd frame
    first, later = set(out[3]), set(out[-1])
    assert first and later and first != later                 # lost > 2 frames -> removed


def test_track_video_frames_without_boxes():
    dets = pd.DataFrame({"frame_index": [0, 1, 3], "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 40.0,
                         "label": 1, "score": 0.9, "distance_m": [5.0, 5.0, 6.0]})
    t = track_video(dets, n_frames=5, cfg=TrackerConfig(), video="v")
    assert t["frame_index"].tolist() == [0, 1, 3] and t["track_id"].nunique() == 1
    assert t["distance_m"].tolist() == [5.0, 5.0, 6.0] and (t["video"] == "v").all()


# ---------------------------------------------------------------- TrackEval wrapper

def _gt_files(tmp_path, n_frames=8):
    from perception.track.mot_data import trackeval_frames

    split = pd.DataFrame({"video": ["vidA", "vidB"], "frames": [n_frames, n_frames]})
    rows = []
    for v, off in [("vidA", 0), ("vidB", 200)]:
        for f in range(n_frames):
            rows.append((v, f, 1, "car", 10 + off + 6 * f, 100, 70 + off + 6 * f, 140))
            rows.append((v, f, 2, "pedestrian", 600 - 4 * f, 200, 630 - 4 * f, 280))
    gt = pd.DataFrame(rows, columns=["video", "frame_index", "track_id", "bdd_category", "x1",
                                     "y1", "x2", "y2"]).assign(crowd=False, ignore=False)
    from perception.track.evaluate import frames_table

    frames = frames_table(split)
    d = tmp_path / "gt"
    d.mkdir()
    for v in split["video"]:
        (d / f"{v}.json").write_text(json.dumps(trackeval_frames(v, frames[frames.video == v],
                                                                  gt[gt.video == v])))
    return split, frames, gt, d


def test_trackeval_perfect_and_broken_tracker(tmp_path):
    pytest.importorskip("trackeval")
    from perception.data.classes import CLASS_TO_ID
    from perception.track.evaluate import (
        bootstrap_delta,
        combine,
        headline,
        run_trackeval,
        write_tracker,
    )

    split, frames, gt, gt_dir = _gt_files(tmp_path)
    perfect = gt.assign(label=gt["bdd_category"].map({"car": CLASS_TO_ID["car"],
                                                      "pedestrian": CLASS_TO_ID["person"]}))
    broken = perfect.copy()
    broken.loc[broken["frame_index"] >= 4, "track_id"] += 10          # an ID switch per track
    vids = split["video"].tolist()
    write_tracker(perfect, frames, vids, tmp_path / "trk" / "perfect")
    write_tracker(broken, frames, vids, tmp_path / "trk" / "broken")
    res = run_trackeval(gt_dir, tmp_path / "trk", ["perfect", "broken"])
    hp = headline(combine(res["perfect"], vids))
    hb = headline(combine(res["broken"], vids))
    assert hp.loc["all_boxes", "HOTA"] == pytest.approx(1.0)
    assert hp.loc["car", "IDF1"] == pytest.approx(1.0) and hp.loc["VEHICLE", "MOTA"] == pytest.approx(1.0)
    assert hb.loc["all_boxes", "IDSW"] == 4 and hb.loc["all_boxes", "HOTA"] < 0.9
    assert hb.loc["all_boxes", "DetA"] == pytest.approx(1.0)       # same boxes, other IDs
    # a repeated video counts twice
    assert headline(combine(res["perfect"], ["vidA", "vidA"])).loc["car", "gt_boxes"] == 16
    ci = bootstrap_delta(res["broken"], res["perfect"], vids, n=10)
    row = ci[(ci.key == "all_boxes") & (ci.stat == "HOTA")].iloc[0]
    assert row["delta"] > 0 and row["ci_low"] > 0
