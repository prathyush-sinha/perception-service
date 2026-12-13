"""Phase 5 steps 3-4 on the laptop: tracker runs + TrackEval, in parallel over CPU cores.

    python scripts/track_local.py check-gt          # TrackEval sanity: labels vs themselves = 1.0
    python scripts/track_local.py tune              # grid on the 50 tune videos (ByteTrack + IoU-only)
    python scripts/track_local.py report            # once: best of each on the 150 report videos

Inputs (laptop copies of the Drive folders, `data/` is not in git):
    data/drive/data/mot/gt/{tune,report}/        from `python -m perception.track.mot_data`
    data/drive/data/mot/detections/d1_s42/       from notebooks/21_mot_detections.ipynb
    experiments/mot_split.csv
Outputs: experiments/track_tune.csv, experiments/track_best.json, reports/track_report.csv,
reports/track_report.json (+ tracker files under data/drive/data/mot/trackers/).

Windows: worker processes start fresh (spawn), hence the `__main__` guard.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from perception.track.bytetrack import TrackerConfig, track_video  # noqa: E402
from perception.track.evaluate import (  # noqa: E402
    bootstrap_delta,
    combine,
    frames_table,
    headline,
    run_trackeval,
    write_tracker,
)

MOT = ROOT / "data/drive/data/mot"
DETS = MOT / "detections/d1_s42"
SPLIT_CSV = ROOT / "experiments/mot_split.csv"

# Tuning grid (DECISIONS.md "Phase 5 step 4 plan"); scores are Platt-calibrated
GRID = {"track_thresh": [0.1, 0.2, 0.3, 0.4, 0.5], "match_iou": [0.05, 0.1, 0.2, 0.3],
        "track_buffer": [3, 6, 10, 15]}
LOW_THRESH = 0.05
FAMILIES = {"byte": {}, "iou": {"second_stage": False, "kalman": False, "fuse_score": False}}
SELECT = ("all_boxes", "HOTA")   # pick the config with the best HOTA over all boxes


def cfg_name(family: str, p: dict) -> str:
    return f"{family}_t{p['track_thresh']:.2f}_m{p['match_iou']:.2f}_b{p['track_buffer']}"


def configs() -> dict[str, TrackerConfig]:
    out = {}
    for fam, fixed in FAMILIES.items():
        for vals in itertools.product(*GRID.values()):
            p = dict(zip(GRID, vals))
            out[cfg_name(fam, p)] = TrackerConfig(low_thresh=LOW_THRESH, **p, **fixed)
    return out


def _track_one(args):
    video, n_frames, cfgs = args
    dets = pd.read_parquet(DETS / f"{video}.parquet")
    return {name: track_video(dets, n_frames, cfg, video) for name, cfg in cfgs.items()}


def track_all(cfgs: dict[str, TrackerConfig], split: pd.DataFrame, out_root: Path,
              workers: int) -> None:
    """Run every config on every video of `split` (parallel over videos) and write
    TrackEval files to out_root/<config>/data/."""
    frames = frames_table(split)
    jobs = [(v, int(n), cfgs) for v, n in zip(split["video"], split["frames"])]
    per_cfg: dict[str, list] = {name: [] for name in cfgs}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_track_one, jobs, chunksize=1), 1):
            for name, df in res.items():
                per_cfg[name].append(df)
            if i % 10 == 0 or i == len(jobs):
                print(f"  tracked {i}/{len(jobs)} videos ({time.time() - t0:.0f} s)", flush=True)
    vids = split["video"].tolist()
    for name, dfs in per_cfg.items():
        write_tracker(pd.concat(dfs, ignore_index=True), frames, vids, out_root / name)


def check_dets(split: pd.DataFrame) -> None:
    missing = [v for v in split["video"] if not (DETS / f"{v}.parquet").exists()]
    if missing:
        sys.exit(f"{len(missing)} videos have no detections in {DETS} (e.g. {missing[0]}): "
                 "copy the Drive folder data/mot/detections/d1_s42/ first")


def cmd_check_gt(args) -> None:
    import numpy as np

    from perception.data.classes import CLASS_TO_ID
    split = pd.read_csv(SPLIT_CSV)
    s = split[split["set"] == "tune"].head(10)
    boxes = pd.read_parquet(MOT / "boxes.parquet")
    b = boxes[boxes["video"].isin(s["video"]) & boxes["category"].notna() & ~boxes["ignore"]
              & ~boxes["crowd"]]
    b = b.assign(label=b["category"].map(CLASS_TO_ID), score=1.0, distance_m=np.nan)
    tmp = MOT / "trackers/_check"
    shutil.rmtree(tmp, ignore_errors=True)
    gt = tmp / "gt"
    gt.mkdir(parents=True)
    for v in s["video"]:
        shutil.copy(MOT / "gt/tune" / f"{v}.json", gt)
    write_tracker(b, frames_table(s), s["video"].tolist(), tmp / "trk" / "labels")
    res = run_trackeval(gt, tmp / "trk", ["labels"], cores=1)
    h = headline(combine(res["labels"], s["video"].tolist()))
    print(h.round(4).to_string())
    ok = (h[["HOTA", "MOTA", "IDF1"]] > 0.999).all().all()
    print("CHECK PASS" if ok else "CHECK FAIL")


def cmd_tune(args) -> None:
    split = pd.read_csv(SPLIT_CSV)
    s = split[split["set"] == "tune"]
    check_dets(s)
    cfgs = configs()
    out_root = MOT / "trackers/tune"
    todo = {k: v for k, v in cfgs.items() if not (out_root / k / "data").exists() or args.force}
    print(f"{len(cfgs)} configs x {len(s)} videos; {len(todo)} to track")
    if todo:
        track_all(todo, s, out_root, args.workers)
    t0 = time.time()
    res = run_trackeval(MOT / "gt/tune", out_root, list(cfgs), cores=args.workers)
    print(f"  TrackEval {time.time() - t0:.0f} s")
    vids = s["video"].tolist()
    rows = []
    for name in cfgs:
        h = headline(combine(res[name], vids))
        r = {"config": name, "family": name.split("_")[0], **cfgs[name].as_dict()}
        for key in ["all_boxes", "class_mean", "HUMAN", "VEHICLE", "BIKE"]:
            for stat in ["HOTA", "MOTA", "IDF1"]:
                r[f"{key}_{stat}"] = h.loc[key, stat]
        r["IDSW"] = h.loc["all_boxes", "IDSW"]
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(f"{SELECT[0]}_{SELECT[1]}", ascending=False)
    t.to_csv(ROOT / "experiments/track_tune.csv", index=False)
    best = {fam: t[t["family"] == fam].iloc[0]["config"] for fam in FAMILIES}
    (ROOT / "experiments/track_best.json").write_text(json.dumps(
        {"select": "_".join(SELECT), "tune_videos": len(vids),
         "best": {fam: {"config": c, **cfgs[c].as_dict()} for fam, c in best.items()}}, indent=1))
    cols = ["config", "all_boxes_HOTA", "class_mean_HOTA", "all_boxes_MOTA", "all_boxes_IDF1", "IDSW"]
    for fam in FAMILIES:
        print(f"\nTop 5 {fam}:")
        print(t[t["family"] == fam][cols].head(5).to_string(index=False, float_format="%.4f"))
    print("\nbest:", best)


def cmd_report(args) -> None:
    out_json = ROOT / "reports/track_report.json"
    if out_json.exists() and not args.force:
        sys.exit(f"{out_json} exists: the report set is used once (DECISIONS). --force to redo.")
    split = pd.read_csv(SPLIT_CSV)
    s = split[split["set"] == "report"]
    check_dets(s)
    best = json.loads((ROOT / "experiments/track_best.json").read_text())["best"]
    cfgs = configs()
    chosen = {fam: best[fam]["config"] for fam in FAMILIES}
    out_root = MOT / "trackers/report"
    track_all({c: cfgs[c] for c in chosen.values()}, s, out_root, args.workers)
    res = run_trackeval(MOT / "gt/report", out_root, list(chosen.values()), cores=args.workers)
    with open(out_root / "per_video_results.pkl", "wb") as f:
        pickle.dump(res, f)
    slices = {"all": s["video"].tolist(),
              "day": s[s["daynight"] == "day"]["video"].tolist(),
              "night": s[s["daynight"] == "night"]["video"].tolist()}
    tables, cis = [], []
    a, b = res[chosen["iou"]], res[chosen["byte"]]
    for sl, vids in slices.items():
        for fam, c in chosen.items():
            h = headline(combine(res[c], vids)).reset_index()
            tables.append(h.assign(slice=sl, tracker=fam, config=c, videos=len(vids)))
        ci = bootstrap_delta(a, b, vids, n=args.resamples, seed=0)
        cis.append(ci.assign(slice=sl, a_tracker="iou", b_tracker="byte"))
    table = pd.concat(tables, ignore_index=True)
    ci = pd.concat(cis, ignore_index=True)
    table.to_csv(ROOT / "reports/track_report.csv", index=False)
    ci.to_csv(ROOT / "reports/track_report_ci.csv", index=False)
    pick = table[table["key"].isin(["all_boxes", "class_mean", "HUMAN", "VEHICLE", "BIKE"])]
    out_json.write_text(json.dumps(
        {"report_videos": len(s), "configs": chosen, "resamples": args.resamples,
         "headline": json.loads(pick.to_json(orient="records")),
         "byte_minus_iou": json.loads(ci[ci["key"].isin(["all_boxes", "class_mean"])]
                                      .to_json(orient="records"))}, indent=1))
    show = table[table["key"].isin(["all_boxes", "class_mean", "HUMAN", "VEHICLE", "BIKE"])]
    print(show.pivot_table(index=["slice", "key"], columns="tracker",
                           values=["HOTA", "MOTA", "IDF1"]).round(4).to_string())
    print("\nByteTrack - IoU-only (95% CI, video bootstrap):")
    print(ci[ci["key"].isin(["all_boxes", "class_mean"])].round(4).to_string(index=False))
    print("\nPer class (all report videos):")
    allp = table[(table["slice"] == "all")].pivot_table(index="key", columns="tracker",
                                                        values=["HOTA", "IDF1", "gt_boxes"])
    print(allp.round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["check-gt", "tune", "report"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--resamples", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"check-gt": cmd_check_gt, "tune": cmd_tune, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
