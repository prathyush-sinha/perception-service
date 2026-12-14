"""Golden-clip regression gate (Phase 6, step 7; DECISIONS.md "Phase 6 step 7 plan").

The CPU image runs the full-graph ONNX model on the first 10 frames of the golden clip and
compares its output with a stored JSON (`tests/golden/expected_d1_v1.json`). It catches
changes in decode, Platt, distances, tracking or the API objects that would change what a
client sees. It is not an accuracy test.

    python -m perception.serve.golden make  --frames DIR --out expected.json
    python -m perception.serve.golden check --frames DIR --expected expected.json

Both read the serving config (`PERCEPTION_SERVE_CONFIG`, default CPU config in the image) and
the model in `PERCEPTION_MODEL_DIR`. `make` runs once, on Modal, in the same CPU image
(`modal run modal_app/serve.py --step golden`); CI runs `check`.

Two runs: `/predict` per frame (min confidence 0.3) and one stream over the 10 frames
(ByteTrack ids). Objects are matched by class and IoU. Objects within `margin` of a threshold
may come and go; all others must match. Track ids are compared as a one-to-one mapping
(the numbers may differ, the identities may not).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

N_FRAMES = 10
REPORT_MIN = 0.3      # /predict min_confidence in the gate (below the 0.5 default: more objects)


@dataclass(frozen=True)
class Tolerance:
    match_iou: float = 0.5        # same object if same class and IoU >= this
    box_iou: float = 0.98         # matched boxes must overlap at least this much
    confidence: float = 0.01      # abs. difference of the Platt confidence
    distance_rel: float = 0.02    # rel. difference of est_distance_m ...
    distance_abs: float = 0.5     # ... or abs. difference in metres
    margin: float = 0.02          # objects this close to a threshold may be missing


def list_frames(frames_dir: str | Path, n: int = N_FRAMES) -> list[Path]:
    frames = sorted(Path(frames_dir).glob("*.jpg"))[:n]
    if len(frames) < n:
        raise FileNotFoundError(f"need {n} JPEG frames in {frames_dir}, found {len(frames)}")
    return frames


def run_clip(engine, frames: list[Path]) -> dict:
    """Engine output on the frames: per frame the /predict objects and the stream objects."""
    session = engine.session()
    out = []
    for f in frames:
        data = f.read_bytes()
        pred, _ = engine.predict(data, min_confidence=REPORT_MIN)
        stream, _ = session.step(data)
        out.append({"name": f.name, "predict": pred, "stream": stream})
    return {"frames": out}


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    if union <= 0:                    # both boxes have zero area: same if within 1 px
        return 1.0 if max(abs(x - y) for x, y in zip(a, b, strict=True)) <= 1.0 else 0.0
    return inter / union


def match(exp: list[dict], act: list[dict], min_iou: float) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by class and IoU, best IoU first -> (i_exp, i_act, iou)."""
    pairs = sorted(((iou(e["bbox"], a["bbox"]), i, j)
                    for i, e in enumerate(exp) for j, a in enumerate(act)
                    if e["class"] == a["class"]), reverse=True)
    used_e, used_a, out = set(), set(), []
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i not in used_e and j not in used_a:
            used_e.add(i)
            used_a.add(j)
            out.append((i, j, v))
    return out


def _dist_ok(e, a, tol: Tolerance) -> bool:
    if e is None or a is None:
        return e is None and a is None
    return abs(e - a) <= max(tol.distance_abs, tol.distance_rel * abs(e))


def compare_objects(exp: list[dict], act: list[dict], where: str, tol: Tolerance,
                    must_above: float) -> tuple[list[str], list[tuple[int, int]]]:
    """-> (problems, matched (i_exp, i_act)). Unmatched objects with confidence below
    `must_above` + margin are allowed (they sit near a threshold)."""
    problems = []
    pairs = match(exp, act, tol.match_iou)
    for i, j, v in pairs:
        e, a = exp[i], act[j]
        tag = f"{where} {e['class']} {e['bbox']}"
        if v < tol.box_iou:
            problems.append(f"{tag}: box moved, IoU {v:.4f} < {tol.box_iou} ({a['bbox']})")
        if abs(e["confidence"] - a["confidence"]) > tol.confidence:
            problems.append(f"{tag}: confidence {e['confidence']} -> {a['confidence']}")
        if not _dist_ok(e["est_distance_m"], a["est_distance_m"], tol):
            problems.append(f"{tag}: distance {e['est_distance_m']} -> {a['est_distance_m']} m")
    limit = must_above + tol.margin
    got_e, got_a = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    for i, e in enumerate(exp):
        if i not in got_e and e["confidence"] >= limit:
            problems.append(f"{where}: missing {e['class']} {e['bbox']} conf {e['confidence']}")
    for j, a in enumerate(act):
        if j not in got_a and a["confidence"] >= limit:
            problems.append(f"{where}: new {a['class']} {a['bbox']} conf {a['confidence']}")
    return problems, [(i, j) for i, j, _ in pairs]


def compare(expected: dict, actual: dict, tol: Tolerance = Tolerance(),
            track_thresh: float = 0.4) -> list[str]:
    """Expected vs actual `run_clip` output -> list of problems (empty = pass)."""
    problems = []
    ef, af = expected["frames"], actual["frames"]
    if [f["name"] for f in ef] != [f["name"] for f in af]:
        return [f"frame names differ: {[f['name'] for f in ef]} vs {[f['name'] for f in af]}"]
    ids_e2a: dict[int, int] = {}
    ids_a2e: dict[int, int] = {}
    for e, a in zip(ef, af, strict=True):
        p, _ = compare_objects(e["predict"], a["predict"], f"{e['name']} predict", tol,
                               REPORT_MIN)
        problems += p
        p, pairs = compare_objects(e["stream"], a["stream"], f"{e['name']} stream", tol,
                                   track_thresh)
        problems += p
        for i, j in pairs:
            te, ta = e["stream"][i]["track_id"], a["stream"][j]["track_id"]
            if ids_e2a.setdefault(te, ta) != ta or ids_a2e.setdefault(ta, te) != te:
                problems.append(f"{e['name']} stream: track {te} (expected) now matches track "
                                f"{ta}, earlier {ids_e2a[te]} / {ids_a2e[ta]} (identity switch)")
    return problems


def _engine(cfg=None, engine=None):
    from perception.serve.config import load_config
    from perception.serve.engine import Engine

    cfg = cfg or load_config()
    return cfg, engine or Engine(cfg)


def _model_sha(cfg) -> str | None:
    card = cfg.path("model_card")
    if card.exists():
        return json.loads(card.read_text())["files"]["onnx"]["sha256"]
    return None


def make(frames_dir: str | Path, out: str | Path, cfg=None, engine=None) -> dict:
    """Run the engine on the frames and write the expected JSON (`cfg` / `engine`: tests)."""
    cfg, engine = _engine(cfg, engine)
    if cfg.backend != "onnx_cpu":
        raise ValueError("make the golden outputs with the CPU config (backend onnx_cpu)")
    from perception.serve.registry import sha256

    res = run_clip(engine, list_frames(frames_dir))
    res.update({"model_name": cfg.model_name, "backend": cfg.backend,
                "provider": engine.provider, "onnx_sha256": sha256(cfg.path("onnx")),
                "registry_onnx_sha256": _model_sha(cfg), "report_min": REPORT_MIN,
                "tolerance": asdict(Tolerance())})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def check(frames_dir: str | Path, expected_path: str | Path, cfg=None,
          engine=None) -> list[str]:
    """Run the engine on the frames and compare with the expected JSON -> problems."""
    from perception.serve.registry import sha256

    expected = json.loads(Path(expected_path).read_text())
    cfg, engine = _engine(cfg, engine)
    have = sha256(cfg.path("onnx"))
    if have != expected["onnx_sha256"]:
        msg = (f"model file differs from the one the golden outputs were made with "
               f"({have[:12]} vs {expected['onnx_sha256'][:12]}): wrong release asset?")
        return [msg]
    actual = run_clip(engine, list_frames(frames_dir, len(expected["frames"])))
    return compare(expected, actual, Tolerance(**expected.get("tolerance", {})),
                   track_thresh=cfg.tracker["track_thresh"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["make", "check"])
    ap.add_argument("--frames", required=True, help="folder with the golden JPEG frames")
    ap.add_argument("--out", help="make: where to write the expected JSON")
    ap.add_argument("--expected", help="check: the stored expected JSON")
    args = ap.parse_args(argv)
    if args.cmd == "make":
        if not args.out:
            ap.error("make needs --out")
        res = make(args.frames, args.out)
        n = sum(len(f["predict"]) for f in res["frames"])
        print(f"written {args.out}: {len(res['frames'])} frames, {n} objects (predict)")
        return 0
    if not args.expected:
        ap.error("check needs --expected")
    problems = check(args.frames, args.expected)
    for p in problems:
        print("FAIL", p)
    print("GOLDEN FAIL" if problems else "GOLDEN PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
