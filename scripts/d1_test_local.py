"""Phase 4 step 6, part B (notebook 18 section 5) on a local machine with many CPU cores.

Paired bootstrap B2 s42 vs D1 s42 on test (200 resamples, one process per core), Platt
refit on val, test ECE. Writes the same files as the notebook:

    <drive>/runs/d1_depth_s42/test/ci_vs_a1_size_s42_test.csv   (saved as soon as it is done)
    <drive>/runs/d1_depth_s42/test/d1_test_report.json, reliability_test.png
    <drive>/handoff/phase4/d1/d1_test_report.json, figures/d1_test_reliability.png

`--drive` is a folder laid out like MyDrive/perception-service: a local copy (e.g.
data/drive) or the Google Drive for desktop folder (e.g. "G:/My Drive/perception-service").
It needs data/manifest/, runs/a1_size_s42/preds_test.parquet and
runs/d1_depth_s42/{preds_test.parquet, preds_val.parquet, slices_val.csv}.

    python scripts/d1_test_local.py --drive data/drive
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drive", required=True, help="folder laid out like MyDrive/perception-service")
    ap.add_argument("--splits", default="data/splits/splits.parquet")
    ap.add_argument("--manifest", default=None, help="default: <drive>/data/manifest")
    ap.add_argument("--jobs", type=int, default=-1, help="worker processes (-1 = all cores)")
    args = ap.parse_args()

    # Worker processes (spawn on Windows) import `perception` too: give them the path.
    sys.path.insert(0, str(SRC))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))

    import pandas as pd

    from perception.eval.final_test import final_test_report, headline

    drive = Path(args.drive)
    manifest = Path(args.manifest) if args.manifest else drive / "data/manifest"
    for p in [Path(args.splits), manifest]:
        if not p.exists():
            raise FileNotFoundError(p)
    print(f"drive: {drive.resolve()} | CPU cores: {os.cpu_count()} | jobs: {args.jobs}", flush=True)
    t0 = time.time()
    rep = final_test_report(drive, "d1_depth_s42", args.splits, manifest, base_run="a1_size_s42",
                            name="d1", handoff="handoff/phase4/d1", slices=False, n_jobs=args.jobs,
                            extra={"platform": "local", "cpu_cores": os.cpu_count()})
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min\n")
    for line in headline(rep, base="B2", new="D1"):
        print(line)
    t = pd.DataFrame(rep["test_overall_ci"]).T[["a", "b", "delta", "delta_ci_low", "delta_ci_high"]]
    print()
    print(t.rename(columns={"a": "B2", "b": "D1"}).to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nfiles: {drive / 'handoff/phase4/d1'}")


if __name__ == "__main__":   # required for worker processes on Windows (spawn)
    main()
