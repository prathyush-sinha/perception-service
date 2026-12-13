"""ByteTrack, a small own version (Phase 5, step 3; DECISIONS.md "Phase 5 choices").

ByteTrack (Zhang et al., ECCV 2022) links detections over frames by box overlap only
(no appearance model). Its idea: also use LOW-score boxes, but only to continue tracks
that already exist (an occluded car often gets a low score), never to start new ones.

Per frame, for each class on its own (a track never changes class):
  1. Predict every track's box with a constant-velocity Kalman filter.
  2. Match high-score boxes (score >= track_thresh) to active + lost tracks (IoU, Hungarian).
  3. Match low-score boxes (low_thresh <= score < track_thresh) to the still-unmatched
     active tracks (IoU >= 0.5).
  4. Active tracks with no box become "lost"; lost longer than `track_buffer` frames -> removed.
  5. New tracks from unmatched high boxes with score >= track_thresh + new_track_margin;
     a new track must be matched again in the next frame to be confirmed (except in frame 0).

`IoU-only` baseline (`second_stage=False, kalman=False`): step 3 is skipped and a track's
predicted box is simply its last box.

Scores are the Platt-calibrated scores (probability that the box is right).
Boxes are x1, y1, x2, y2 in pixels; frames are processed in order, one call per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

TRACKED, LOST, REMOVED = 0, 1, 2


@dataclass(frozen=True)
class TrackerConfig:
    track_thresh: float = 0.5        # high / low split
    low_thresh: float = 0.1          # below this a box is ignored
    new_track_margin: float = 0.1    # new track needs score >= track_thresh + margin
    match_iou: float = 0.2           # stage 1 minimum IoU (ByteTrack's match_thresh 0.8 = 1 - IoU)
    low_match_iou: float = 0.5       # stage 2 minimum IoU
    new_match_iou: float = 0.3       # unconfirmed tracks, minimum IoU
    track_buffer: int = 6            # frames a lost track is kept (5 fps: 6 frames = 1.2 s)
    fuse_score: bool = True          # stage 1 cost = 1 - IoU * score (as ByteTrack on MOT17)
    second_stage: bool = True        # False = no low-score matching (IoU-only baseline)
    kalman: bool = True              # False = predicted box = last box
    output_kalman_box: bool = False  # output the Kalman-smoothed box (ByteTrack) or the matched
                                     # detection box (default: closer to the object at 5 fps)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


IOU_ONLY = TrackerConfig(second_stage=False, kalman=False, fuse_score=False)


# ---------------------------------------------------------------- Kalman filter (x, y, a, h)

class KalmanXYAH:
    """Constant-velocity Kalman filter on (center x, center y, aspect w/h, height),
    the same model and noise rules as ByteTrack / DeepSORT."""

    _std_pos, _std_vel = 1.0 / 20, 1.0 / 160

    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, z: np.ndarray):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self._std_pos * h, 2 * self._std_pos * h, 1e-2, 2 * self._std_pos * h,
               10 * self._std_vel * h, 10 * self._std_vel * h, 1e-5, 10 * self._std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(np.square([self._std_pos * h, self._std_pos * h, 1e-2, self._std_pos * h,
                               self._std_vel * h, self._std_vel * h, 1e-5, self._std_vel * h]))
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]))
        s = self.H @ cov @ self.H.T + r
        k = np.linalg.solve(s, (cov @ self.H.T).T).T
        mean = mean + k @ (z - self.H @ mean)
        cov = cov - k @ s @ k.T
        return mean, cov


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(-1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def assign(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian matching; pairs with cost > max_cost are not matched."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]
    mr, mc = {r for r, _ in pairs}, {c for _, c in pairs}
    return (pairs, [r for r in range(cost.shape[0]) if r not in mr],
            [c for c in range(cost.shape[1]) if c not in mc])


# ---------------------------------------------------------------- tracks

@dataclass
class Track:
    track_id: int
    box: np.ndarray                 # last output box (xyxy)
    score: float
    distance_m: float
    mean: np.ndarray | None = None  # Kalman state
    cov: np.ndarray | None = None
    state: int = TRACKED
    confirmed: bool = False
    last_frame: int = 0
    hits: int = 1
    extra: dict = field(default_factory=dict)

    def predicted_box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean) if self.mean is not None else self.box


class _ClassTracker:
    """ByteTrack for one class."""

    def __init__(self, cfg: TrackerConfig, next_id):
        self.cfg, self.next_id = cfg, next_id
        self.kf = KalmanXYAH() if cfg.kalman else None
        self.tracks: list[Track] = []

    def _update(self, t: Track, box, score, dist, frame):
        if self.kf is not None:
            t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(box))
        use_kf = self.kf is not None and self.cfg.output_kalman_box
        t.box = xyah_to_xyxy(t.mean) if use_kf else box.copy()
        t.score, t.distance_m, t.state, t.last_frame = float(score), float(dist), TRACKED, frame
        t.hits += 1

    def step(self, frame: int, boxes: np.ndarray, scores: np.ndarray, dists: np.ndarray,
             first_frame: bool) -> list[Track]:
        cfg = self.cfg
        if self.kf is not None:
            for t in self.tracks:
                if t.state == LOST:   # ByteTrack: a lost track's velocity in h is not used
                    t.mean = t.mean.copy()
                    t.mean[7] = 0
                t.mean, t.cov = self.kf.predict(t.mean, t.cov)
        hi = np.where(scores >= cfg.track_thresh)[0]
        lo = np.where((scores >= cfg.low_thresh) & (scores < cfg.track_thresh))[0]

        confirmed = [t for t in self.tracks if t.confirmed and t.state in (TRACKED, LOST)]
        unconfirmed = [t for t in self.tracks if not t.confirmed and t.state == TRACKED]
        updated: list[Track] = []

        # stage 1: high boxes vs confirmed (active + lost) tracks
        pred = np.array([t.predicted_box() for t in confirmed]).reshape(-1, 4)
        iou = iou_matrix(pred, boxes[hi])
        cost = 1 - (iou * scores[hi][None, :] if cfg.fuse_score else iou)
        pairs, _, _ = assign(cost, 1 - cfg.match_iou)
        # with score fusion a pair can pass the cost limit with a low IoU: keep the IoU rule too
        pairs = [(r, c) for r, c in pairs if iou[r, c] >= cfg.match_iou]
        for r, c in pairs:
            self._update(confirmed[r], boxes[hi[c]], scores[hi[c]], dists[hi[c]], frame)
            updated.append(confirmed[r])
        matched_r = {r for r, _ in pairs}
        rest_t = [r for r in range(len(confirmed)) if r not in matched_r]
        matched_c = {c for _, c in pairs}
        rest_hi = [hi[c] for c in range(len(hi)) if c not in matched_c]

        # stage 2: low boxes vs still-unmatched ACTIVE tracks
        left = [confirmed[r] for r in rest_t]
        if cfg.second_stage and len(lo):
            active = [t for t in left if t.state == TRACKED]
            pred2 = np.array([t.predicted_box() for t in active]).reshape(-1, 4)
            pairs2, _, _ = assign(1 - iou_matrix(pred2, boxes[lo]), 1 - cfg.low_match_iou)
            for r, c in pairs2:
                self._update(active[r], boxes[lo[c]], scores[lo[c]], dists[lo[c]], frame)
                updated.append(active[r])
        for t in left:
            if t not in updated and t.state == TRACKED:
                t.state = LOST

        # unconfirmed tracks vs remaining high boxes
        rest_hi = np.array(rest_hi, dtype=int)
        pred3 = np.array([t.predicted_box() for t in unconfirmed]).reshape(-1, 4)
        iou3 = iou_matrix(pred3, boxes[rest_hi])
        cost3 = 1 - (iou3 * scores[rest_hi][None, :] if cfg.fuse_score else iou3)
        pairs3, _, _ = assign(cost3, 1 - cfg.new_match_iou)
        pairs3 = [(r, c) for r, c in pairs3 if iou3[r, c] >= cfg.new_match_iou]
        for r, c in pairs3:
            t = unconfirmed[r]
            self._update(t, boxes[rest_hi[c]], scores[rest_hi[c]], dists[rest_hi[c]], frame)
            t.confirmed = True
            updated.append(t)
        used3, kept3 = {c for _, c in pairs3}, {r for r, _ in pairs3}
        for r, t in enumerate(unconfirmed):
            if r not in kept3:
                t.state = REMOVED

        # new tracks
        for c in range(len(rest_hi)):
            if c in used3:
                continue
            i = rest_hi[c]
            if scores[i] < cfg.track_thresh + cfg.new_track_margin:
                continue
            t = Track(self.next_id(), boxes[i].copy(), float(scores[i]), float(dists[i]),
                      last_frame=frame, confirmed=first_frame)
            if self.kf is not None:
                t.mean, t.cov = self.kf.initiate(xyxy_to_xyah(boxes[i]))
            self.tracks.append(t)
            updated.append(t)

        # drop old lost tracks
        for t in self.tracks:
            if t.state == LOST and frame - t.last_frame > cfg.track_buffer:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        return [t for t in updated if t.confirmed and t.state == TRACKED]


class ByteTracker:
    """Class-aware tracker over one video. `update` once per frame, in order."""

    def __init__(self, cfg: TrackerConfig = TrackerConfig()):
        self.cfg = cfg
        self._id = 0
        self._per_class: dict[int, _ClassTracker] = {}
        self.frame = -1

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def update(self, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
               dists: np.ndarray | None = None) -> list[tuple[int, int, np.ndarray, float, float]]:
        """Returns (track_id, label, box xyxy, score, distance_m) of the tracks shown this frame."""
        self.frame += 1
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores, labels = np.asarray(scores, float), np.asarray(labels, int)
        dists = np.full(len(scores), np.nan) if dists is None else np.asarray(dists, float)
        out = []
        for lab in sorted(set(labels.tolist()) | set(self._per_class)):
            ct = self._per_class.setdefault(lab, _ClassTracker(self.cfg, self._next_id))
            m = labels == lab
            for t in ct.step(self.frame, boxes[m], scores[m], dists[m], first_frame=self.frame == 0):
                out.append((t.track_id, lab, t.box.copy(), t.score, t.distance_m))
        return out


TRACK_COLS = ["video", "frame_index", "track_id", "label", "x1", "y1", "x2", "y2", "score",
              "distance_m"]


def track_video(dets: pd.DataFrame, n_frames: int, cfg: TrackerConfig, video: str = "") -> pd.DataFrame:
    """Run the tracker over one video's cached detections (columns frame_index, x1..y2,
    label, score, distance_m). Frames with no boxes still advance the tracker."""
    tr = ByteTracker(cfg)
    by_frame = {k: g for k, g in dets.groupby("frame_index")} if len(dets) else {}
    rows = []
    empty = np.zeros((0, 4))
    for f in range(n_frames):
        g = by_frame.get(f)
        if g is None:
            res = tr.update(empty, np.zeros(0), np.zeros(0, int))
        else:
            res = tr.update(g[["x1", "y1", "x2", "y2"]].to_numpy(), g["score"].to_numpy(),
                            g["label"].to_numpy(), g["distance_m"].to_numpy())
        rows += [(video, f, tid, lab, *box, s, d) for tid, lab, box, s, d in res]
    return pd.DataFrame(rows, columns=TRACK_COLS)
