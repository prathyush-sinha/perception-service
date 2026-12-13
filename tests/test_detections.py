"""Detection cache on MOT frames (Phase 5, step 2). CPU, small random model."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from perception.track.detections import (
    DET_COLS,
    check_frames,
    detect_frames,
    extract_video,
    load_detections,
    session_videos,
    videos_todo,
    write_atomic,
    write_meta,
    zip_frames,
)

VIDS = ["b1c66a42-6f7d68ca", "b1c81faa-3df17267"]


def _jpg(h=72, w=128, seed=0):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def mot_zip(tmp_path):
    p = tmp_path / "images20-track-val-1.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("bdd100k/images/track/val/", b"")
        for v, n in zip(VIDS, [3, 2]):
            for f in range(n):
                zf.writestr(f"bdd100k/images/track/val/{v}/{v}-{f + 1:07d}.jpg", _jpg(seed=f))
        zf.writestr("bdd100k/images/track/val/readme.txt", b"x")
    return p


def test_zip_frames_and_checks(mot_zip):
    fr = zip_frames(mot_zip)
    assert len(fr) == 5 and fr["frame_index"].tolist() == [0, 1, 2, 0, 1]
    split = pd.DataFrame({"video": VIDS, "frames": [3, 2]})
    assert check_frames(fr, split)["pass"].all()
    bad = check_frames(fr.drop(index=1), pd.DataFrame({"video": VIDS + ["ffffffff-00000000"],
                                                         "frames": [3, 2, 5]})).set_index("check")["pass"]
    assert not bad["label videos missing in zip"] and not bad["videos with another frame count"]
    assert not bad["videos with gaps in frame numbers"]


def test_session_split():
    v = [f"v{i}" for i in range(5)]
    assert session_videos(v, None) == v
    assert session_videos(v, 0) + session_videos(v, 1) != v
    assert sorted(session_videos(v, 0) + session_videos(v, 1)) == v


def test_extract_and_detect(mot_zip, tmp_path):
    from perception.models.detector import build_detector

    fr = zip_frames(mot_zip)
    with zipfile.ZipFile(mot_zip) as zf:
        paths = extract_video(zf, fr, VIDS[0], tmp_path / "frames")
    assert [p.name for p in paths] == ["000000.jpg", "000001.jpg", "000002.jpg"]
    torch.manual_seed(0)
    model = build_detector(pretrained=False, input_size=(128, 72), depth={"enabled": True},
                           box_score_thresh=0.0).eval()
    det = detect_frames(model, paths, platt=(0.951, -1.474), batch_size=2, num_workers=0,
                        device="cpu", input_wh=(128, 72), score_min=0.0)
    assert set(det["frame_index"]) <= {0, 1, 2} and len(det) > 0
    assert list(det.columns) == DET_COLS[1:]
    assert (det["score"] < det["score_raw"]).all()          # Platt b < 0 lowers scores here
    assert det["distance_m"].notna().all()
    write_atomic(det, tmp_path / "out" / f"{VIDS[0]}.parquet")
    assert videos_todo(tmp_path / "out", VIDS) == [VIDS[1]]
    all_det = load_detections(tmp_path / "out")
    assert list(all_det.columns) == DET_COLS and set(all_det["video"]) == {VIDS[0]}


def test_meta_guard(tmp_path):
    write_meta(tmp_path, {"model": "a", "score_min": 0.05})
    write_meta(tmp_path, {"model": "a", "score_min": 0.05})
    with pytest.raises(RuntimeError):
        write_meta(tmp_path, {"model": "b", "score_min": 0.05})
