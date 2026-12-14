"""TrackEval wrapper: HOTA, MOTA, IDF1 on the MOT val videos (Phase 5, steps 3-4).

TrackEval (github.com/JonathonLuiten/TrackEval, pinned commit) reads one JSON per video
for the ground truth (`perception.track.mot_data` writes them) and the same layout for a
tracker's output (`write_tracker` below). It scores each class on its own, then combines:

    cls_comb_det_av   all boxes together (dominated by cars)
    cls_comb_cls_av   mean over the 7 classes ("mHOTA"; thin classes weigh as much as car)
    HUMAN / VEHICLE / BIKE   class groups (pedestrian + rider, car + truck + bus, bicycle + motorcycle)

`combine` redoes TrackEval's own combining for any list of videos (with repeats), so
day / night slices and the video bootstrap need only one TrackEval run per tracker.

TrackEval still uses `np.bool`, `np.float`, `np.int` (removed in numpy 1.24+);
`_numpy_aliases` puts them back after scipy and numpy.ma are imported. It runs when this
module is imported: on Windows, TrackEval's worker processes start fresh (spawn) and only
re-import the main script, so a patch made later inside a function never reaches them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from perception.data.classes import ID_TO_CLASS
from perception.track.mot_data import EVAL_CLASSES, OURS_TO_BDD, trackeval_frames

TRACKEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"
METRIC_NAMES = ["HOTA", "CLEAR", "Identity"]
GROUPS = {"HUMAN": ["pedestrian", "rider"], "VEHICLE": ["car", "truck", "bus"],
          "BIKE": ["motorcycle", "bicycle"]}
SUMMARY_KEYS = ["all_boxes", "class_mean", *GROUPS, *EVAL_CLASSES]
_KEY_NAMES = {"cls_comb_det_av": "all_boxes", "cls_comb_cls_av": "class_mean"}


def _numpy_aliases() -> None:
    import numpy.ma  # noqa: F401  (must load before the aliases below)
    import scipy.optimize  # noqa: F401

    # Only where the name is missing (NumPy 1.24-1.26: all three; NumPy 2: float, int).
    # NumPy 2 has `np.bool` again (= np.bool_); replacing it with Python's bool breaks
    # pandas / pyarrow later in the same process.
    for name, typ in [("bool", bool), ("float", float), ("int", int)]:
        if not hasattr(np, name):
            try:
                setattr(np, name, typ)
            except Exception:  # noqa: BLE001, S110
                pass


_numpy_aliases()


def import_trackeval():
    _numpy_aliases()
    import trackeval

    return trackeval


# ---------------------------------------------------------------- tracker files

def write_tracker(tracks: pd.DataFrame, frames: pd.DataFrame, videos: list[str],
                  out_dir: str | Path) -> Path:
    """Tracker output (columns video, frame_index, track_id, label 1-7, x1..y2) ->
    `<out_dir>/data/<video>.json`, one entry per frame of each video in `videos`."""
    d = Path(out_dir) / "data"
    d.mkdir(parents=True, exist_ok=True)
    t = tracks.copy()
    t["bdd_category"] = t["label"].map(lambda i: OURS_TO_BDD[ID_TO_CLASS[int(i)]])
    t["ignore"], t["crowd"] = False, False
    by_video = dict(tuple(t.groupby("video"))) if len(t) else {}
    fr = dict(tuple(frames.groupby("video")))
    for v in videos:
        data = trackeval_frames(v, fr[v], by_video.get(v, t.iloc[0:0]))
        (d / f"{v}.json").write_text(json.dumps(data))
    return d


def frames_table(split: pd.DataFrame) -> pd.DataFrame:
    """video, frame_index, file_name for every frame (from `experiments/mot_split.csv`);
    the same names as the label file (`<video>-0000001.jpg` = frame 0)."""
    rows = [(v, f, f"{v}/{v}-{f + 1:07d}.jpg") for v, n in zip(split["video"], split["frames"])
            for f in range(int(n))]
    return pd.DataFrame(rows, columns=["video", "frame_index", "file_name"])


# ---------------------------------------------------------------- running TrackEval

def run_trackeval(gt_dir: str | Path, trackers_dir: str | Path, trackers: list[str],
                  cores: int = 1, classes: list[str] = EVAL_CLASSES) -> dict:
    """Per-video results {tracker: {video: {class: {metric: fields}}}} (TrackEval's own
    combined results are dropped; use `combine`)."""
    te = import_trackeval()
    ev = te.Evaluator({"USE_PARALLEL": cores > 1, "NUM_PARALLEL_CORES": cores,
                       "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                       "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                       "PRINT_ONLY_COMBINED": True, "OUTPUT_EMPTY_CLASSES": False,
                       "BREAK_ON_ERROR": True, "LOG_ON_ERROR": None})
    ds = te.datasets.BDD100K({"GT_FOLDER": str(gt_dir), "TRACKERS_FOLDER": str(trackers_dir),
                              "OUTPUT_FOLDER": str(Path(trackers_dir) / "_trackeval_out"),
                              "TRACKERS_TO_EVAL": list(trackers), "CLASSES_TO_EVAL": list(classes),
                              "PRINT_CONFIG": False})
    metrics = [te.metrics.HOTA({"PRINT_CONFIG": False}), te.metrics.CLEAR({"PRINT_CONFIG": False}),
               te.metrics.Identity({"PRINT_CONFIG": False})]
    res, msg = ev.evaluate([ds], metrics)
    bad = {k: v for k, v in msg["BDD100K"].items() if v != "Success"}
    if bad:
        raise RuntimeError(f"TrackEval failed: {bad}")
    out = {}
    for tr in trackers:
        r = res["BDD100K"][tr]
        out[tr] = {seq: {c: {m: r[seq][c][m] for m in METRIC_NAMES} for c in classes}
                   for seq in r if seq != "COMBINED_SEQ"}
    return out


def _metrics():
    te = import_trackeval()
    return {"HOTA": te.metrics.HOTA({"PRINT_CONFIG": False}),
            "CLEAR": te.metrics.CLEAR({"PRINT_CONFIG": False}),
            "Identity": te.metrics.Identity({"PRINT_CONFIG": False})}


def combine(per_seq: dict, videos: list[str], metrics: dict | None = None,
            classes: list[str] = EVAL_CLASSES) -> dict:
    """TrackEval's combining over `videos` (repeats allowed, for the bootstrap):
    per class over videos, then all_boxes, class_mean and the 3 groups."""
    metrics = metrics or _metrics()
    out = {}
    for c in classes:
        out[c] = {m: met.combine_sequences({f"{i}": per_seq[v][c][m] for i, v in enumerate(videos)})
                  for m, met in metrics.items()}
    cls_res = {c: out[c] for c in classes}
    out["all_boxes"] = {m: met.combine_classes_det_averaged({c: cls_res[c][m] for c in classes})
                        for m, met in metrics.items()}
    out["class_mean"] = {m: met.combine_classes_class_averaged({c: cls_res[c][m] for c in classes})
                         for m, met in metrics.items()}
    for g, members in GROUPS.items():
        mem = [c for c in members if c in classes]
        out[g] = {m: met.combine_classes_det_averaged({c: cls_res[c][m] for c in mem})
                  for m, met in metrics.items()}
    return out


def headline(comb: dict) -> pd.DataFrame:
    """One row per class / combination: HOTA, DetA, AssA, MOTA, IDF1, IDSW, GT boxes."""
    rows = []
    for k in SUMMARY_KEYS:
        if k not in comb:
            continue
        h, c, i = comb[k]["HOTA"], comb[k]["CLEAR"], comb[k]["Identity"]
        rows.append({"key": k, "HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])),
                     "AssA": float(np.mean(h["AssA"])), "MOTA": float(c["MOTA"]),
                     "IDF1": float(i["IDF1"]), "IDSW": float(c["IDSW"]),
                     "gt_boxes": float(c["CLR_TP"] + c["CLR_FN"])})
    return pd.DataFrame(rows).set_index("key")


def bootstrap_delta(per_seq_a: dict, per_seq_b: dict, videos: list[str], n: int = 200,
                    seed: int = 0, keys: list[str] = SUMMARY_KEYS,
                    stats: tuple[str, ...] = ("HOTA", "MOTA", "IDF1")) -> pd.DataFrame:
    """Paired video bootstrap of b - a: resample videos with replacement (same draw for
    both trackers), recombine, take the difference. 95% percentile CI."""
    metrics = _metrics()
    rng = np.random.default_rng(seed)
    base_a, base_b = headline(combine(per_seq_a, videos, metrics)), headline(combine(per_seq_b, videos, metrics))
    draws = {(k, s): [] for k in keys for s in stats}
    for _ in range(n):
        vids = list(rng.choice(videos, size=len(videos), replace=True))
        ha = headline(combine(per_seq_a, vids, metrics))
        hb = headline(combine(per_seq_b, vids, metrics))
        for k in keys:
            if k in ha.index and k in hb.index:
                for s in stats:
                    draws[(k, s)].append(hb.loc[k, s] - ha.loc[k, s])
    rows = []
    for (k, s), d in draws.items():
        if not d or k not in base_a.index:
            continue
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"key": k, "stat": s, "a": base_a.loc[k, s], "b": base_b.loc[k, s],
                     "delta": base_b.loc[k, s] - base_a.loc[k, s], "ci_low": lo, "ci_high": hi,
                     "clear": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)
