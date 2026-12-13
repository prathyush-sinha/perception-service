"""Detection cache for tracking: the served model on every MOT val frame (Phase 5, step 2).

The tracker (step 3-4) runs many times with different settings on the CPU, so the
detector runs only once per frame, here, on a Colab T4:

    model  D1 s42 (PyTorch, autocast fp16, batch 8), 1280 x 720
    keep   boxes with raw score >= 0.05 (top 100 per frame); Platt-calibrated score too
    depth  per-box distance (median of the box's central half of the depth map)

One Parquet file per video on Drive, written atomically (temp file, then rename), so a
re-run skips finished videos; two Colab sessions can split the videos (even / odd).

Frames come from the official zip `images20-track-val-1.zip`: members
`.../<video>/<video>-0000001.jpg`; frame index = number - 1 (the labels' `frame_id`).
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FRAME_RE = re.compile(r"(?:^|/)([0-9a-f]{8}-[0-9a-f]{8})/\1-(\d{7})\.jpg$")
SCORE_MIN = 0.05
DET_COLS = ["video", "frame_index", "x1", "y1", "x2", "y2", "label", "score_raw", "score",
            "distance_m"]


def zip_frames(zip_path: str | Path) -> pd.DataFrame:
    """Frame list of the MOT images zip: video, frame_index, member (path inside the zip)."""
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.namelist():
            hit = FRAME_RE.search(m)
            if hit:
                rows.append((hit.group(1), int(hit.group(2)) - 1, m))
    return pd.DataFrame(rows, columns=["video", "frame_index", "member"]).sort_values(
        ["video", "frame_index"], ignore_index=True)


def check_frames(frames: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Zip frame counts vs `experiments/mot_split.csv` (from the labels). One row per check."""
    n = frames.groupby("video").size()
    want = split.set_index("video")["frames"]
    missing = sorted(set(want.index) - set(n.index))
    wrong = [v for v in want.index if v in n.index and n[v] != want[v]]
    gaps = frames.groupby("video")["frame_index"].agg(lambda s: s.max() - s.min() + 1 != len(s)).sum()
    rows = [("videos in zip", int(len(n)), len(n) >= len(want)),
            ("frames in zip", int(len(frames)), True),
            ("label videos missing in zip", len(missing), not missing),
            ("videos with another frame count", len(wrong), not wrong),
            ("videos with gaps in frame numbers", int(gaps), gaps == 0)]
    return pd.DataFrame([{"check": c, "value": v, "pass": bool(p)} for c, v, p in rows])


def session_videos(videos: list[str], session: int | None, n_sessions: int = 2) -> list[str]:
    """Videos for one Colab session (sorted names, every n-th); None = all."""
    v = sorted(videos)
    return v if session is None else v[session::n_sessions]


def extract_video(zf: zipfile.ZipFile, frames: pd.DataFrame, video: str, out_dir: str | Path) -> list[Path]:
    """Unzip one video's frames to `out_dir/<video>/<frame_index>.jpg`; returns the paths in order."""
    d = Path(out_dir) / video
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in frames[frames["video"] == video].itertuples(index=False):
        p = d / f"{r.frame_index:06d}.jpg"
        if not p.exists():
            p.write_bytes(zf.read(r.member))
        paths.append(p)
    return paths


class _Frames(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        return pil_to_tensor(Image.open(self.paths[i]).convert("RGB")).float().div_(255)


@torch.inference_mode()
def detect_frames(model, paths: list[Path], platt: tuple[float, float], batch_size: int = 8,
                  num_workers: int = 2, device: str = "cuda", fp16: bool = True,
                  score_min: float = SCORE_MIN, input_wh: tuple[int, int] = (1280, 720)) -> pd.DataFrame:
    """Detections for frames in order (frame_index = position). Columns `DET_COLS` without `video`."""
    from perception.eval.calibration import apply_platt
    from perception.models.depth_head import add_box_distances

    loader = torch.utils.data.DataLoader(_Frames(paths), batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, collate_fn=list)
    rows, i = [], 0
    for batch in loader:
        x = [t.to(device, non_blocking=True) for t in batch]
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device != "cpu"):
            outs = model(x)
        if "depth" in outs[0]:
            outs = add_box_distances(outs, input_wh)
        for out in outs:
            s = out["scores"].float().cpu().numpy()
            keep = s >= score_min
            b = out["boxes"].float().cpu().numpy()[keep]
            dist = (out["distance_m"].float().cpu().numpy()[keep] if "distance_m" in out
                    else np.full(int(keep.sum()), np.nan, np.float32))
            rows.append(pd.DataFrame({
                "frame_index": i, "x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3],
                "label": out["labels"].cpu().numpy()[keep].astype(np.int64), "score_raw": s[keep],
                "score": apply_platt(s[keep], *platt).astype(np.float32),
                "distance_m": dist.astype(np.float32)}))
            i += 1
    if not rows:
        return pd.DataFrame(columns=DET_COLS[1:])
    return pd.concat(rows, ignore_index=True)


def write_atomic(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def videos_todo(out_dir: str | Path, videos: list[str]) -> list[str]:
    return [v for v in videos if not (Path(out_dir) / f"{v}.parquet").exists()]


def write_meta(out_dir: str | Path, meta: dict) -> None:
    """meta.json describes how the cache was made; a re-run with other settings stops."""
    p = Path(out_dir) / "meta.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k for k in meta if old.get(k) != meta[k]}
        if diff:
            raise RuntimeError(f"{p} was made with other settings {sorted(diff)}: use a new folder")
    else:
        p.write_text(json.dumps(meta, indent=1))


def load_detections(out_dir: str | Path, videos: list[str] | None = None) -> pd.DataFrame:
    """All cached videos (or `videos`) as one table with a `video` column."""
    files = sorted(Path(out_dir).glob("*.parquet"))
    files = [f for f in files if not f.name.endswith(".tmp.parquet")
             and (videos is None or f.stem in set(videos))]
    if not files:
        return pd.DataFrame(columns=DET_COLS)
    return pd.concat([pd.read_parquet(f).assign(video=f.stem) for f in files],
                     ignore_index=True)[DET_COLS]
