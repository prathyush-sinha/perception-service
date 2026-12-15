"""Promotion gate (Phase 7 step 1; DECISIONS.md "Promotion gate rule").

A candidate registry version replaces `production` only if every check passes:

    map_noninferior   val mAP delta (cand - prod), paired bootstrap CI low >= -0.005
    slice_<name>      no gated slice (day, night, rainy, small, occluded, hard_cases)
                      loses more than 0.02 mAP with a CI that excludes 0 (a real drop)
    depth_delta1      depth delta<1.25 vs the teacher drops at most 0.01
    golden            the golden-clip regression gate passes
    better            clearly better mAP (CI low > 0 and delta >= 0.010 = 2 x D1 seed std)
                      or server p50 >= 10% lower

Why not "beats production on mAP" alone: a retrain of the same recipe differs from
production only by seed noise (val mAP std ~0.002-0.005), so it would almost never pass;
a candidate must instead be no worse anywhere and better at something.

Three parts, so the rule can be tested without models or MLflow:
    collect_evidence   predictions -> numbers (COCO eval + paired bootstrap; slow)
    decide             numbers + rule -> decision (pure)
    apply_decision     decision -> MLflow tags and aliases (promote keeps `previous`)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from perception.eval.metrics import evaluate, paired_bootstrap
from perception.eval.slices import evaluate_slices, image_slices

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "gate.yaml"


@dataclass(frozen=True)
class GateRule:
    map_noninferiority: float = -0.005
    map_gain_min: float = 0.010          # "clearly better" also needs delta >= 2 x seed std
    slice_max_drop: float = 0.02
    depth_delta1_max_drop: float = 0.01
    speedup_min: float = 0.10
    require_golden: bool = True


@dataclass(frozen=True)
class GateConfig:
    model_name: str = "perception-d1"
    production_alias: str = "production"
    candidate_alias: str = "candidate"
    previous_alias: str = "previous"
    bootstrap: dict = field(default_factory=lambda: {"n": 200, "seed": 42, "alpha": 0.05})
    rule: GateRule = GateRule()
    gated_slices: tuple[str, ...] = ("day", "night", "rainy", "small", "occluded", "hard_cases")


def load_config(path: str | Path = DEFAULT_CONFIG) -> GateConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return GateConfig(
        model_name=raw["model_name"], production_alias=raw["production_alias"],
        candidate_alias=raw["candidate_alias"], previous_alias=raw["previous_alias"],
        bootstrap=dict(raw["bootstrap"]), rule=GateRule(**raw["rule"]),
        gated_slices=tuple(raw["gated_slices"]))


# ---------------------------------------------------------------- evidence

def slice_maps(boxes: pd.DataFrame, dets: pd.DataFrame, val_names: list[str],
               images: pd.DataFrame | None, hard_names: list[str]) -> dict[str, float]:
    """Slice name -> mAP. Val image/object slices, `small` = mAP_small on all val images,
    `hard_cases` = mAP on the whole hard-case set."""
    t = evaluate_slices(boxes, dets, val_names, images=images)
    out = {str(k): float(t.loc[k, "mAP"]) for k in t.index}
    out["small"] = float(t.loc["all", "mAP_small"])
    if hard_names:
        out["hard_cases"] = float(evaluate(boxes, dets, hard_names)["mAP"])
    return out


def slice_cis(boxes: pd.DataFrame, dets_prod: pd.DataFrame, dets_cand: pd.DataFrame,
              val_names: list[str], hard_names: list[str], images: pd.DataFrame | None,
              slices: tuple[str, ...], boot: dict, n_jobs: int = -1) -> dict[str, dict]:
    """Paired bootstrap CI of the mAP delta (cand - prod) for each gated slice, so a slice
    fails only on a real drop (a small slice such as rainy, 183 val images, is noisy)."""
    img = image_slices(images, val_names) if images is not None else {}
    jobs = {}
    for s in slices:
        if s in img:
            jobs[s] = (img[s], "mAP", None)
        elif s == "small":
            jobs[s] = (val_names, "mAP_small", None)
        elif s == "occluded" and "occluded" in boxes:
            jobs[s] = (val_names, "mAP", ~boxes["occluded"].astype(bool))
        elif s == "hard_cases" and hard_names:
            jobs[s] = (hard_names, "mAP", None)
    out = {}
    for s, (names, key, ignore) in jobs.items():
        if not names:
            continue
        r = paired_bootstrap(boxes, dets_prod, dets_cand, names, [key], n=boot["n"],
                             seed=boot["seed"], alpha=boot["alpha"], ignore=ignore,
                             n_jobs=n_jobs).loc[key]
        out[s] = {"images": len(names), "delta": float(r["delta"]),
                  "ci_low": float(r["delta_ci_low"]), "ci_high": float(r["delta_ci_high"])}
    return out


def collect_evidence(boxes: pd.DataFrame, dets_prod: pd.DataFrame, dets_cand: pd.DataFrame,
                     val_names: list[str], hard_names: list[str],
                     prod_extra: dict, cand_extra: dict,
                     images: pd.DataFrame | None = None,
                     cfg: GateConfig = GateConfig(), n_jobs: int = -1) -> dict:
    """Everything `decide` needs. `*_extra` = {"depth_delta1", "server_p50_ms",
    "golden_pass"} for that model (from the depth eval, the T4 timing run and the golden gate)."""
    b = cfg.bootstrap
    boot = paired_bootstrap(boxes, dets_prod, dets_cand, val_names, ["mAP"], n=b["n"],
                            seed=b["seed"], alpha=b["alpha"], n_jobs=n_jobs).loc["mAP"]
    return {
        "slice_ci": slice_cis(boxes, dets_prod, dets_cand, val_names, hard_names, images,
                              cfg.gated_slices, b, n_jobs),
        "map": {"production": float(boot["a"]), "candidate": float(boot["b"]),
                "delta": float(boot["delta"]), "ci_low": float(boot["delta_ci_low"]),
                "ci_high": float(boot["delta_ci_high"]), "bootstrap": dict(b)},
        "slices": {"production": slice_maps(boxes, dets_prod, val_names, images, hard_names),
                   "candidate": slice_maps(boxes, dets_cand, val_names, images, hard_names)},
        **{k: {"production": prod_extra.get(k), "candidate": cand_extra.get(k)}
           for k in ("depth_delta1", "server_p50_ms", "golden_pass")},
        "images": {"val": len(val_names), "hard_cases": len(hard_names)},
    }


# ---------------------------------------------------------------- decision

def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _check(name: str, passed: bool, value, threshold, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold,
            "detail": detail}


def decide(evidence: dict, cfg: GateConfig = GateConfig()) -> dict:
    """Pure rule. NaN or missing numbers fail their check (the gate never passes on
    missing evidence). Returns {"decision": "promote" | "reject", "checks", "failed"}."""
    r = cfg.rule
    checks = []

    m = evidence["map"]
    lo = _num(m.get("ci_low"))
    checks.append(_check("map_noninferior", lo >= r.map_noninferiority, lo,
                         r.map_noninferiority,
                         f"mAP delta {_num(m.get('delta')):+.4f}, CI low {lo:+.4f} "
                         f"(must be >= {r.map_noninferiority:+.4f})"))

    sp, sc = evidence["slices"]["production"], evidence["slices"]["candidate"]
    cis = evidence.get("slice_ci", {})
    for s in cfg.gated_slices:
        d = _num(sc.get(s)) - _num(sp.get(s))
        ci = cis.get(s)
        # A slice fails only on a drop past the limit that its CI says is real (CI high < 0).
        # Without a CI the point drop alone decides (missing evidence never helps a candidate).
        real = _num(ci["ci_high"]) < 0 if ci else True
        big = not d >= -r.slice_max_drop          # NaN counts as a drop
        ci_txt = (f", CI [{_num(ci['ci_low']):+.4f}, {_num(ci['ci_high']):+.4f}] on "
                  f"{ci['images']} images" if ci else ", no CI")
        checks.append(_check(f"slice_{s}", not (big and real), d, -r.slice_max_drop,
                             f"{s} mAP {_num(sp.get(s)):.4f} -> {_num(sc.get(s)):.4f} "
                             f"({d:+.4f}{ci_txt}; fails only if drop > {r.slice_max_drop} "
                             "and the CI excludes 0)"))

    dp = _num(evidence["depth_delta1"]["production"])
    dc = _num(evidence["depth_delta1"]["candidate"])
    checks.append(_check("depth_delta1", dc - dp >= -r.depth_delta1_max_drop, dc - dp,
                         -r.depth_delta1_max_drop,
                         f"depth delta<1.25 {dp:.4f} -> {dc:.4f} ({dc - dp:+.4f})"))

    if r.require_golden:
        g = evidence["golden_pass"]["candidate"] is True
        checks.append(_check("golden", g, evidence["golden_pass"]["candidate"], True,
                             "golden clip " + ("passes" if g else "fails or not run")))

    tp = _num(evidence["server_p50_ms"]["production"])
    tc = _num(evidence["server_p50_ms"]["candidate"])
    speedup = 1 - tc / tp if tp > 0 else math.nan
    delta = _num(m.get("delta"))
    # "Clearly better" = CI above 0 (image noise) and delta >= 2 x seed std (seed noise,
    # experiments/protocol.md): a same-recipe retrain must not pass on seed luck.
    better_map, faster = lo > 0 and delta >= r.map_gain_min, speedup >= r.speedup_min
    checks.append(_check("better", better_map or faster,
                         {"map_ci_low": lo, "map_delta": delta, "speedup": speedup},
                         {"map_ci_low": 0.0, "map_delta": r.map_gain_min,
                          "speedup": r.speedup_min},
                         f"mAP clearly better (CI low {lo:+.4f} > 0 and delta {delta:+.4f} >= "
                         f"{r.map_gain_min}): {'yes' if better_map else 'no'}; server p50 "
                         f"{tp:.1f} -> {tc:.1f} ms ({speedup:+.1%}, needs "
                         f">= {r.speedup_min:.0%}): {'yes' if faster else 'no'}"))

    failed = [c["name"] for c in checks if not c["passed"]]
    return {"decision": "reject" if failed else "promote", "checks": checks, "failed": failed}


def reason(decision: dict) -> str:
    """One line for MLflow tags and logs."""
    if decision["decision"] == "promote":
        return "all checks pass"
    by = {c["name"]: c["detail"] for c in decision["checks"]}
    return "; ".join(by[n] for n in decision["failed"])


# ---------------------------------------------------------------- registry

def _version_by_alias(client, name: str, alias: str):
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def apply_decision(client, candidate_version: str | int, decision: dict,
                   cfg: GateConfig = GateConfig(), report_uri: str | None = None) -> dict:
    """Tag the candidate version; on promote move `production` to it and point
    `previous` at the old production version (for `rollback`). Returns what changed."""
    name, v = cfg.model_name, str(candidate_version)
    passed = decision["decision"] == "promote"
    tags = {"gate": "pass" if passed else "reject", "gate_reason": reason(decision)[:4000],
            "gate_time": datetime.now(UTC).isoformat(timespec="seconds")}
    if report_uri:
        tags["gate_report"] = report_uri
    for k, val in tags.items():
        client.set_model_version_tag(name, v, k, val)

    out = {"version": v, "decision": decision["decision"], "production_before": None,
           "production_after": None}
    prod = _version_by_alias(client, name, cfg.production_alias)
    out["production_before"] = out["production_after"] = prod and str(prod.version)
    if passed:
        if prod is not None and str(prod.version) != v:
            client.set_registered_model_alias(name, cfg.previous_alias, str(prod.version))
        client.set_registered_model_alias(name, cfg.production_alias, v)
        if _version_by_alias(client, name, cfg.candidate_alias) is not None:
            client.delete_registered_model_alias(name, cfg.candidate_alias)
        out["production_after"] = v
    return out


def rollback(client, cfg: GateConfig = GateConfig()) -> dict:
    """Swap `production` and `previous` (undo the last promotion)."""
    name = cfg.model_name
    prev = _version_by_alias(client, name, cfg.previous_alias)
    prod = _version_by_alias(client, name, cfg.production_alias)
    if prev is None:
        raise RuntimeError(f"{name} has no '{cfg.previous_alias}' alias: nothing to roll back to")
    client.set_registered_model_alias(name, cfg.production_alias, str(prev.version))
    if prod is not None:
        client.set_registered_model_alias(name, cfg.previous_alias, str(prod.version))
        client.set_model_version_tag(name, str(prod.version), "gate_rollback",
                                     datetime.now(UTC).isoformat(timespec="seconds"))
    return {"production_before": prod and str(prod.version), "production_after": str(prev.version)}


def write_report(path: str | Path, candidate_version: str | int, evidence: dict,
                 decision: dict, cfg: GateConfig = GateConfig()) -> Path:
    """`reports/gate_v<N>.json`: rule, evidence and every check with its reason."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"model_name": cfg.model_name, "candidate_version": str(candidate_version),
              "decision": decision["decision"], "reason": reason(decision),
              "rule": asdict(cfg.rule), "gated_slices": list(cfg.gated_slices),
              "checks": decision["checks"], "evidence": evidence,
              "time": datetime.now(UTC).isoformat(timespec="seconds")}
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return path
