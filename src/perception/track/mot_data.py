"""BDD100K MOT 2020 val labels -> tables, checks, video split, TrackEval files (Phase 5, step 1).

Input: the MASA copy of the box_track_20 val labels in COCO format
(`bdd_box_track_val_cocofmt.json`, DECISIONS.md "Tracking labels source"):
videos, images (one per frame, `frame_id` from 0), annotations with
`instance_id` (restarts in each video), `bbox` = x, y, w, h, `iscrowd`, `ignore`.

Class map to our 7 classes (DECISIONS.md "Target classes"):
    pedestrian -> person, bicycle -> bike, motorcycle -> motor, others keep their name;
    train is not one of ours -> it becomes an ignore region ("other vehicle").

TrackEval's BDD100K reader wants one JSON per video: a list of frames
`{"name", "videoName", "index", "labels": [{"id", "category", "box2d": {x1, y1, x2, y2},
"attributes": {"Crowd": bool}}]}` with BDD class names. Labels that are a
distractor class ("other person", "other vehicle", "trailer") or Crowd are
ignore regions: a tracker box mostly inside one is not counted as a false positive.
Boxes with `ignore` = 1 in the COCO file are such distractors, so they are
written as "other person" (human) or "other vehicle" (all others).

    python -m perception.track.mot_data --labels data/drive/data/raw/mot/bdd_box_track_val_cocofmt.json \
        --manifest data/drive/data/manifest --out data/drive/data/mot --split-csv experiments/mot_split.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# BDD name -> our class name (None = not ours)
BDD_TO_OURS = {"pedestrian": "person", "rider": "rider", "car": "car", "truck": "truck",
               "bus": "bus", "bicycle": "bike", "motorcycle": "motor", "train": None}
OURS_TO_BDD = {v: k for k, v in BDD_TO_OURS.items() if v}
EVAL_CLASSES = [OURS_TO_BDD[c] for c in ["car", "truck", "bus", "person", "rider", "bike", "motor"]]
HUMAN = {"pedestrian", "rider"}
IMG_W, IMG_H = 1280, 720

N_TUNE = 50
SPLIT_SEED = 0


def load_mot_coco(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """COCO JSON -> (frames, boxes).

    frames: video, frame_index, image_id, file_name, width, height
    boxes:  video, frame_index, track_id (instance_id), bdd_category, category (ours or None),
            x1, y1, x2, y2, crowd, ignore"""
    d = json.loads(Path(path).read_text())
    vid_name = {v["id"]: v["name"] for v in d["videos"]}
    cats = {c["id"]: c["name"] for c in d["categories"]}
    frames = pd.DataFrame(d["images"]).rename(columns={"id": "image_id", "frame_id": "frame_index"})
    frames["video"] = frames["video_id"].map(vid_name)
    frames = frames[["video", "frame_index", "image_id", "file_name", "width", "height"]]
    a = pd.DataFrame(d["annotations"])
    if a.empty:
        a = pd.DataFrame(columns=["image_id", "category_id", "instance_id", "bbox", "iscrowd", "ignore"])
    xywh = np.array(a["bbox"].tolist(), dtype=np.float64).reshape(-1, 4)
    key = frames.set_index("image_id")
    boxes = pd.DataFrame({
        "video": a["image_id"].map(key["video"]).to_numpy(),
        "frame_index": a["image_id"].map(key["frame_index"]).to_numpy(),
        "track_id": a["instance_id"].astype("int64").to_numpy(),
        "bdd_category": a["category_id"].map(cats).to_numpy(),
        "x1": xywh[:, 0], "y1": xywh[:, 1], "x2": xywh[:, 0] + xywh[:, 2], "y2": xywh[:, 1] + xywh[:, 3],
        "crowd": a["iscrowd"].astype(bool).to_numpy(),
        "ignore": a["ignore"].astype(bool).to_numpy(),
    })
    boxes["category"] = boxes["bdd_category"].map(BDD_TO_OURS)
    order = ["video", "frame_index", "track_id", "bdd_category", "category", "x1", "y1", "x2", "y2",
             "crowd", "ignore"]
    return (frames.sort_values(["video", "frame_index"], ignore_index=True),
            boxes[order].sort_values(["video", "frame_index", "track_id"], ignore_index=True))


def check_mot(frames: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Data checks; one row per check with value and pass."""
    per_video = frames.groupby("video")["frame_index"].agg(["min", "max", "count", "nunique"])
    contiguous = bool(((per_video["min"] == 0) & (per_video["max"] == per_video["count"] - 1)
                       & (per_video["nunique"] == per_video["count"])).all())
    known = frames.set_index(["video", "frame_index"]).index
    box_key = pd.MultiIndex.from_frame(boxes[["video", "frame_index"]])
    dup = boxes.duplicated(["video", "frame_index", "track_id"]).sum()
    w, h = boxes["x2"] - boxes["x1"], boxes["y2"] - boxes["y1"]
    oob = ((boxes["x1"] < -1) | (boxes["y1"] < -1) | (boxes["x2"] > IMG_W + 1)
           | (boxes["y2"] > IMG_H + 1)).mean() if len(boxes) else 0.0
    # a track should keep one class; the BDD labels have a few that switch (e.g. car/pedestrian).
    # TrackEval scores each class on its own, so such a track just counts as two; allow <= 1%.
    cls_per_track = boxes.groupby(["video", "track_id"])["bdd_category"].nunique()
    rows = [
        ("videos", frames["video"].nunique(), lambda v: v > 0),
        ("frames", len(frames), lambda v: v > 0),
        ("frame size 1280x720", bool(((frames["width"] == IMG_W) & (frames["height"] == IMG_H)).all()),
         bool),
        ("frame index 0..n-1 per video", contiguous, bool),
        ("boxes on a known frame", bool(box_key.isin(known).all()), bool),
        ("duplicate (frame, track id)", int(dup), lambda v: v == 0),
        ("boxes with w or h <= 0", int(((w <= 0) | (h <= 0)).sum()), lambda v: v == 0),
        ("share of boxes outside the frame", float(oob), lambda v: v <= 0.001),
        ("share of tracks that change class", float((cls_per_track > 1).mean()) if len(cls_per_track)
         else 0.0, lambda v: v <= 0.01),
        ("unknown BDD classes", sorted(set(boxes["bdd_category"]) - set(BDD_TO_OURS)), lambda v: not v),
    ]
    return pd.DataFrame([{"check": n, "value": v, "pass": bool(f(v))} for n, v, f in rows])


def video_table(frames: pd.DataFrame, boxes: pd.DataFrame, manifest_dir: str | Path | None) -> pd.DataFrame:
    """One row per video: frames, boxes, tracks, timeofday / weather from the 100k manifest
    (a video's name is the name of its 100k keyframe image)."""
    t = frames.groupby("video").size().rename("frames").to_frame()
    ours = boxes[boxes["category"].notna() & ~boxes["ignore"] & ~boxes["crowd"]]
    t["boxes"] = ours.groupby("video").size()
    t["tracks"] = ours.groupby("video")["track_id"].nunique()
    t = t.fillna(0).astype(int).reset_index()
    if manifest_dir is not None:
        meta = pd.read_parquet(Path(manifest_dir) / "images",
                               columns=["image_name", "timeofday", "weather"])
        meta[["timeofday", "weather"]] = meta[["timeofday", "weather"]].astype(str)
        t = t.merge(meta.rename(columns={"image_name": "video"}), on="video", how="left")
    else:
        t["timeofday"], t["weather"] = "undefined", "undefined"
    t[["timeofday", "weather"]] = t[["timeofday", "weather"]].fillna("undefined")
    return t


def day_night(timeofday: pd.Series) -> pd.Series:
    """Slice used for tracking: night vs day (daytime, dawn/dusk and undefined count as day)."""
    return np.where(timeofday.eq("night"), "night", "day")


def split_videos(videos: pd.DataFrame, n_tune: int = N_TUNE, seed: int = SPLIT_SEED) -> pd.Series:
    """'tune' / 'report' per video. Stratified by timeofday: each stratum gives
    round(n_tune * share) videos to tune (largest remainders fix the total)."""
    rng = np.random.default_rng(seed)
    strata = videos["timeofday"].astype(str)
    sizes = strata.value_counts().sort_index()
    exact = sizes / sizes.sum() * n_tune
    take = np.floor(exact).astype(int)
    rest = n_tune - int(take.sum())
    take[(exact - take).sort_values(ascending=False, kind="stable").index[:rest]] += 1
    out = pd.Series("report", index=videos.index)
    for s, k in take.items():
        idx = videos.index[strata.eq(s)].to_numpy()
        idx = idx[np.argsort(videos.loc[idx, "video"].to_numpy())]   # order-independent
        out.loc[rng.choice(idx, size=int(k), replace=False)] = "tune"
    return out


def trackeval_frames(video: str, frames: pd.DataFrame, boxes: pd.DataFrame,
                     category_col: str = "bdd_category") -> list[dict]:
    """GT (or tracker output) for one video in TrackEval's BDD100K layout, one entry per frame.
    GT rows with `ignore` become distractors; `crowd` sets attributes.Crowd;
    train becomes "other vehicle" (not one of our classes)."""
    by_frame = {k: g for k, g in boxes.groupby("frame_index")} if len(boxes) else {}
    out = []
    for _, fr in frames.sort_values("frame_index").iterrows():
        labels = []
        g = by_frame.get(fr["frame_index"])
        if g is not None:
            for r in g.itertuples(index=False):
                cat = getattr(r, category_col)
                ignore = bool(getattr(r, "ignore", False))
                if ignore or cat not in EVAL_CLASSES:
                    cat = "other person" if cat in HUMAN else "other vehicle"
                labels.append({"id": int(r.track_id), "category": cat,
                               "box2d": {"x1": float(r.x1), "y1": float(r.y1),
                                         "x2": float(r.x2), "y2": float(r.y2)},
                               "attributes": {"Crowd": bool(getattr(r, "crowd", False))}})
        out.append({"name": Path(fr["file_name"]).name, "videoName": video,
                    "index": int(fr["frame_index"]), "labels": labels})
    return out


def write_trackeval_gt(frames: pd.DataFrame, boxes: pd.DataFrame, split: pd.DataFrame,
                       out_dir: str | Path) -> dict[str, int]:
    """`<out_dir>/gt/<tune|report>/<video>.json` (TrackEval reads every file in a folder,
    so each set has its own folder). Returns files per set."""
    out_dir = Path(out_dir)
    counts = {}
    bx = dict(tuple(boxes.groupby("video")))
    for s, g in split.groupby("set"):
        d = out_dir / "gt" / s
        d.mkdir(parents=True, exist_ok=True)
        for v in g["video"]:
            fr = frames[frames["video"] == v]
            data = trackeval_frames(v, fr, bx.get(v, boxes.iloc[0:0]))
            (d / f"{v}.json").write_text(json.dumps(data))
        counts[s] = len(g)
    return counts


def summary(frames, boxes, videos, checks) -> dict:
    ours = boxes[boxes["category"].notna() & ~boxes["ignore"] & ~boxes["crowd"]]
    by_set = videos.groupby("set").agg(videos=("video", "size"), frames=("frames", "sum"),
                                       boxes=("boxes", "sum"), tracks=("tracks", "sum"))
    mix = pd.crosstab(videos["set"], videos["timeofday"])
    return {
        "videos": int(frames["video"].nunique()), "frames": int(len(frames)),
        "boxes_all": int(len(boxes)), "boxes_ours": int(len(ours)),
        "crowd": int(boxes["crowd"].sum()), "ignore": int(boxes["ignore"].sum()),
        "train_boxes_as_ignore": int((boxes["bdd_category"] == "train").sum()),
        "boxes_by_class": {str(k): int(v) for k, v in ours["category"].value_counts().items()},
        "tracks_by_class": {str(k): int(v) for k, v in
                            ours.groupby("category")[["video", "track_id"]].apply(
                                lambda g: len(g.drop_duplicates())).items()},
        "by_set": {s: {k: int(v) for k, v in r.items()} for s, r in by_set.iterrows()},
        "timeofday_by_set": {s: {k: int(v) for k, v in r.items()} for s, r in mix.iterrows()},
        "checks_pass": bool(checks["pass"].all()),
        "split": {"n_tune": N_TUNE, "seed": SPLIT_SEED, "stratified_by": "timeofday"},
    }


def leak_check(videos: pd.DataFrame, splits_path: str | Path) -> dict[str, int]:
    """How many MOT videos are images in our detection splits (video name = keyframe name)."""
    s = pd.read_parquet(splits_path, columns=["image_name", "split"])
    names = set(videos["video"])
    return {str(k): int(g["image_name"].isin(names).sum()) for k, g in s.groupby("split")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 step 1: MOT val labels -> tables, split, TrackEval GT")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--manifest", default=None, help="100k manifest dir (for timeofday)")
    ap.add_argument("--splits", default="data/splits/splits.parquet")
    ap.add_argument("--out", required=True, help="folder for parquet tables and gt/")
    ap.add_argument("--split-csv", default="experiments/mot_split.csv")
    ap.add_argument("--summary", default="reports/mot_data_summary.json")
    args = ap.parse_args()

    frames, boxes = load_mot_coco(args.labels)
    checks = check_mot(frames, boxes)
    videos = video_table(frames, boxes, args.manifest)
    videos["set"] = split_videos(videos, n_tune=N_TUNE, seed=SPLIT_SEED)
    videos["daynight"] = day_night(videos["timeofday"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames.to_parquet(out / "frames.parquet", index=False)
    boxes.to_parquet(out / "boxes.parquet", index=False)
    videos.to_parquet(out / "videos.parquet", index=False)
    Path(args.split_csv).parent.mkdir(parents=True, exist_ok=True)
    videos[["video", "set", "timeofday", "daynight", "frames"]].sort_values("video").to_csv(
        args.split_csv, index=False)
    files = write_trackeval_gt(frames, boxes, videos, out)
    s = summary(frames, boxes, videos, checks)
    s["gt_files"] = files
    if args.splits and Path(args.splits).exists():
        s["videos_in_detection_splits"] = leak_check(videos, args.splits)
    s["checks"] = [{k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                    for k, v in r.items()} for r in checks.to_dict("records")]
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(s, indent=1, default=str))
    print(checks.to_string(index=False))
    print(json.dumps({k: s[k] for k in ["videos", "frames", "boxes_ours", "by_set", "timeofday_by_set",
                                        "videos_in_detection_splits"] if k in s}, indent=1))


if __name__ == "__main__":
    main()
