"""COCO mAP with pycocotools: overall, per class, by object size (Phase 2, step 2).

Metric keys (native pixels, maxDets=100):
    mAP      mAP@[.5:.95]          mAP50   mAP@.5
    mAP_small / mAP_medium / mAP_large     AR100
    AP_<class>, AP50_<class>               (NaN when the class has no GT boxes)
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from pycocotools.cocoeval import COCOeval

from perception.data.classes import CLASS_TO_ID, CLASSES
from perception.eval.coco import build_coco_gt, detections_to_coco

SUMMARY_KEYS = ["mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large"]
_STATS_INDEX = {"mAP": 0, "mAP50": 1, "mAP75": 2, "mAP_small": 3, "mAP_medium": 4,
                "mAP_large": 5, "AR100": 8}


def _mean_valid(p: np.ndarray) -> float:
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def evaluate(
    boxes: pd.DataFrame,
    dets: pd.DataFrame,
    names: list[str],
    ignore: pd.Series | None = None,
) -> dict[str, float]:
    """mAP for the images in `names`. `boxes`: GT rows (image_name, category, x1..y2);
    `dets`: prediction rows (predictions.PRED_COLS); `ignore`: optional bool per GT row."""
    gt = build_coco_gt(boxes, names, ignore)
    results = detections_to_coco(dets, names)
    n_gt = sum(1 for a in gt.dataset["annotations"] if not a["iscrowd"])
    out: dict[str, float] = {"images": len(names), "gt_boxes": n_gt}
    keys = [*_STATS_INDEX] + [f"AP_{c}" for c in CLASSES] + [f"AP50_{c}" for c in CLASSES]
    if not results or n_gt == 0:
        # No detections: every metric is 0 where GT exists, NaN where it doesn't.
        out.update({k: (0.0 if n_gt else float("nan")) for k in keys})
        if n_gt:
            present = {a["category_id"] for a in gt.dataset["annotations"] if not a["iscrowd"]}
            for c in CLASSES:
                if CLASS_TO_ID[c] not in present:
                    out[f"AP_{c}"] = out[f"AP50_{c}"] = float("nan")
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    for k, i in _STATS_INDEX.items():
        v = float(ev.stats[i])
        out[k] = v if v > -1 else float("nan")

    # precision: [T iou thresholds, R recall points, K classes, A area ranges, M maxDets]
    prec = ev.eval["precision"]
    cat_ids = list(ev.params.catIds)
    for c in CLASSES:
        k = cat_ids.index(CLASS_TO_ID[c])
        out[f"AP_{c}"] = _mean_valid(prec[:, :, k, 0, -1])
        out[f"AP50_{c}"] = _mean_valid(prec[0, :, k, 0, -1])
    return out


def bootstrap_ci(
    boxes: pd.DataFrame,
    dets: pd.DataFrame,
    names: list[str],
    keys: list[str],
    n: int = 100,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Percentile bootstrap CI over images (resampled with replacement). Slow: one full
    COCO eval per resample, so use it for final reports, not every run."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        sample = list(rng.choice(names, size=len(names), replace=True))
        m = evaluate(boxes, dets, sample)
        draws.append([m[k] for k in keys])
    arr = np.array(draws, dtype=float)
    point = evaluate(boxes, dets, names)
    return pd.DataFrame({
        "value": [point[k] for k in keys],
        "ci_low": np.nanpercentile(arr, 100 * alpha / 2, axis=0),
        "ci_high": np.nanpercentile(arr, 100 * (1 - alpha / 2), axis=0),
    }, index=keys)


_BOOT: dict = {}


def _boot_init(boxes, dets_a, dets_b, ignore) -> None:
    _BOOT.update(boxes=boxes, a=dets_a, b=dets_b, ignore=ignore)


def _boot_one(args) -> tuple[list[float], list[float]]:
    sample, keys = args
    ma = evaluate(_BOOT["boxes"], _BOOT["a"], sample, ignore=_BOOT["ignore"])
    mb = evaluate(_BOOT["boxes"], _BOOT["b"], sample, ignore=_BOOT["ignore"])
    return [ma[k] for k in keys], [mb[k] for k in keys]


def paired_bootstrap(
    boxes: pd.DataFrame,
    dets_a: pd.DataFrame,
    dets_b: pd.DataFrame,
    names: list[str],
    keys: list[str],
    n: int = 100,
    seed: int = 42,
    alpha: float = 0.05,
    ignore: pd.Series | None = None,
    min_score: float = 0.0,
    n_jobs: int = -1,
    progress: bool = False,
) -> pd.DataFrame:
    """Bootstrap CIs for model A, model B and B - A on the *same* resampled images.

    Resamples are drawn up front from `seed`, so results do not depend on `n_jobs`
    (-1 = all CPU cores, 1 = no worker processes). `min_score` > 0 drops low-score
    detections from the resamples only; keep 0 (default) so point values and CIs use the
    same detections (DECISIONS.md "B1 CIs (val)": a cut-off breaks AR100 CIs).
    Returns one row per key: a, b, delta and their percentile CIs.
    """
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    rng = np.random.default_rng(seed)
    samples = [list(rng.choice(names, size=len(names), replace=True)) for _ in range(n)]
    da = dets_a[dets_a["score"] >= min_score]
    db = dets_b[dets_b["score"] >= min_score]
    jobs = (os.cpu_count() or 1) if n_jobs in (-1, None) else max(1, n_jobs)
    jobs = min(jobs, n)
    tasks = [(s, keys) for s in samples]
    if jobs == 1:
        _boot_init(boxes, da, db, ignore)
        it = map(_boot_one, tasks)
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it, total=n, desc="bootstrap")
        results = list(it)
    else:
        # forkserver/spawn, not fork: torch makes the notebook process multi-threaded, and
        # fork() from a multi-threaded process can deadlock. Workers need `perception` on
        # PYTHONPATH (the notebooks set it).
        method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context(method), initializer=_boot_init,
                                 initargs=(boxes, da, db, ignore)) as ex:
            it = ex.map(_boot_one, tasks, chunksize=max(1, n // (4 * jobs)))
            if progress:
                from tqdm.auto import tqdm
                it = tqdm(it, total=n, desc=f"bootstrap ({jobs} processes)")
            results = list(it)
    _BOOT.clear()
    a = np.array([r[0] for r in results], float)
    b = np.array([r[1] for r in results], float)
    pa, pb = evaluate(boxes, dets_a, names, ignore=ignore), evaluate(boxes, dets_b, names, ignore=ignore)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)

    def pct(x, q):
        import warnings

        with warnings.catch_warnings():  # all-NaN columns (class absent in a slice) -> NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(x, q, axis=0)

    return pd.DataFrame({
        "a": [pa[k] for k in keys], "a_ci_low": pct(a, lo), "a_ci_high": pct(a, hi),
        "b": [pb[k] for k in keys], "b_ci_low": pct(b, lo), "b_ci_high": pct(b, hi),
        "delta": [pb[k] - pa[k] for k in keys],
        "delta_ci_low": pct(b - a, lo), "delta_ci_high": pct(b - a, hi),
    }, index=keys)
