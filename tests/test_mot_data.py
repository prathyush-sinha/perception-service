"""MOT val labels -> tables, checks, split, TrackEval files (Phase 5, step 1)."""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from perception.track.mot_data import (
    EVAL_CLASSES,
    check_mot,
    load_mot_coco,
    main,
    split_videos,
    trackeval_frames,
    video_table,
    write_trackeval_gt,
)

CATS = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def _coco(n_videos=2, n_frames=3):
    d = {"categories": [{"id": i + 1, "name": c} for i, c in enumerate(CATS)],
         "videos": [{"id": v + 1, "name": f"vid{v}"} for v in range(n_videos)], "images": [],
         "annotations": []}
    img_id = ann_id = 0
    for v in range(n_videos):
        for f in range(n_frames):
            img_id += 1
            d["images"].append({"id": img_id, "video_id": v + 1, "frame_id": f, "height": 720,
                                "width": 1280, "file_name": f"vid{v}/vid{v}-{f + 1:07d}.jpg"})
            for inst, cat, crowd, ign in [(1, 3, 0, 0), (2, 1, 0, 0), (3, 6, 0, 0), (4, 3, 1, 0),
                                          (5, 1, 0, 1)]:
                ann_id += 1
                d["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": cat,
                                         "instance_id": inst, "iscrowd": crowd, "ignore": ign,
                                         "bbox": [10.0 * inst, 20.0, 30.0, 40.0], "area": 1200.0})
    return d


@pytest.fixture
def labels(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(_coco()))
    return p


def test_load_maps_classes_and_boxes(labels):
    frames, boxes = load_mot_coco(labels)
    assert len(frames) == 6 and frames["frame_index"].tolist()[:3] == [0, 1, 2]
    assert len(boxes) == 30
    r = boxes.iloc[0]
    assert (r.video, r.frame_index, r.track_id, r.bdd_category, r.category) == ("vid0", 0, 1, "car", "car")
    assert (r.x1, r.y1, r.x2, r.y2) == (10.0, 20.0, 40.0, 60.0)       # xywh -> xyxy
    m = boxes.drop_duplicates("bdd_category").set_index("bdd_category")["category"]
    assert m["pedestrian"] == "person" and pd.isna(m["train"])
    assert boxes["crowd"].sum() == 6 and boxes["ignore"].sum() == 6


def test_checks_pass_and_catch_problems(labels):
    frames, boxes = load_mot_coco(labels)
    c = check_mot(frames, boxes).set_index("check")
    assert c["pass"].all(), c
    bad = boxes.copy()
    bad.loc[0, "x2"] = bad.loc[0, "x1"]                               # zero width
    bad = pd.concat([bad, bad.iloc[[1]]])                             # duplicate track in a frame
    c = check_mot(frames.iloc[1:], bad).set_index("check")["pass"]    # frame 0 of vid0 missing
    assert not c["boxes with w or h <= 0"] and not c["duplicate (frame, track id)"]
    assert not c["frame index 0..n-1 per video"] and not c["boxes on a known frame"]


def test_split_is_stratified_and_reproducible():
    v = pd.DataFrame({"video": [f"v{i:03d}" for i in range(200)],
                      "timeofday": ["daytime"] * 108 + ["night"] * 71 + ["dawn/dusk"] * 20 + ["undefined"]})
    s1, s2 = split_videos(v), split_videos(v.sample(frac=1, random_state=1).sort_index())
    assert (s1 == "tune").sum() == 50 and s1.equals(s2)
    tune = v[s1 == "tune"]["timeofday"].value_counts()
    assert tune["daytime"] == 27 and tune["night"] == 18 and tune["dawn/dusk"] == 5


def test_trackeval_frames_layout(labels):
    frames, boxes = load_mot_coco(labels)
    fr, bx = frames[frames.video == "vid0"], boxes[boxes.video == "vid0"]
    data = trackeval_frames("vid0", fr, bx)
    assert [d["index"] for d in data] == [0, 1, 2] and data[0]["name"] == "vid0-0000001.jpg"
    cats = {lab["id"]: lab["category"] for lab in data[0]["labels"]}
    assert cats == {1: "car", 2: "pedestrian", 3: "other vehicle", 4: "car", 5: "other person"}
    crowd = {lab["id"]: lab["attributes"]["Crowd"] for lab in data[0]["labels"]}
    assert crowd[4] and not crowd[1]
    assert set(EVAL_CLASSES) == set(CATS) - {"train"}


def test_frames_without_boxes_are_kept(labels):
    frames, boxes = load_mot_coco(labels)
    data = trackeval_frames("vid0", frames[frames.video == "vid0"],
                            boxes[(boxes.video == "vid0") & (boxes.frame_index != 1)])
    assert len(data) == 3 and data[1]["labels"] == []


def test_write_gt_and_cli(labels, tmp_path, monkeypatch):
    frames, boxes = load_mot_coco(labels)
    vids = video_table(frames, boxes, None).assign(set=["tune", "report"])
    counts = write_trackeval_gt(frames, boxes, vids, tmp_path / "out")
    assert counts == {"report": 1, "tune": 1}
    assert (tmp_path / "out/gt/tune/vid0.json").exists()

    out, csv, summ = tmp_path / "mot", tmp_path / "split.csv", tmp_path / "s.json"
    monkeypatch.setattr(sys, "argv", ["x", "--labels", str(labels), "--out", str(out),
                                      "--split-csv", str(csv), "--summary", str(summ),
                                      "--splits", str(tmp_path / "none.parquet")])
    monkeypatch.setattr("perception.track.mot_data.N_TUNE", 1)
    main()
    s = json.loads(summ.read_text())
    assert s["videos"] == 2 and s["frames"] == 6 and s["checks_pass"]
    assert s["boxes_ours"] == 12           # car + pedestrian, without crowd / ignore / train
    assert s["train_boxes_as_ignore"] == 6
    assert list(pd.read_csv(csv).columns) == ["video", "set", "timeofday", "daynight", "frames"]
    assert (out / "frames.parquet").exists() and (out / "boxes.parquet").exists()
