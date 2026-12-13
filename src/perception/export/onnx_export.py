"""ONNX export of the served model and a parity check vs PyTorch (Phase 5, step 5).

The graph takes ONE image and returns the same things as the PyTorch model in eval mode:

    input  image  float32 [3, H, W], RGB, values 0-1 (H, W = 720, 1280 for D1)
    output boxes  float32 [N, 4]  x1, y1, x2, y2 in input pixels
           scores float32 [N]     raw softmax scores (Platt is applied after, in numpy)
           labels int64   [N]     class id 1-7
           depth  float32 [h, w]  metres (180 x 320 for D1); only for a model with a depth head

N <= 100 varies per image. Resize, normalize and NMS are inside the graph, so
the server only has to decode the JPEG. The input size is fixed (no dynamic axes):
every BDD100K frame is 1280 x 720.

    python -m perception.export.onnx_export --ckpt runs/d1_depth_s42/ckpts/best.ckpt \
        --out models/d1_s42_fp32.onnx

Uses the TorchScript exporter (`dynamo=False`): torchvision's detection models
export with it at opset 17; the dynamo exporter does not handle them yet.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

OPSET = 17
INPUT_NAME = "image"
DET_OUTPUTS = ["boxes", "scores", "labels"]


class ExportWrapper(nn.Module):
    """One image tensor in, plain tensors out (ONNX cannot return a list of dicts)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.has_depth = hasattr(model, "depth_head")
        self.eval()   # a new Module starts in train mode; the exporter restores that mode after

    def forward(self, image: torch.Tensor):
        out = self.model([image])[0]
        if self.has_depth:
            return out["boxes"], out["scores"], out["labels"], out["depth"]
        return out["boxes"], out["scores"], out["labels"]


def output_names(model: nn.Module) -> list[str]:
    return DET_OUTPUTS + (["depth"] if hasattr(model, "depth_head") else [])


def load_checkpoint_model(ckpt: str | Path) -> nn.Module:
    """The torchvision model inside a Lightning checkpoint, on CPU, eval mode, fp32."""
    from perception.train.module import DetectorModule

    return DetectorModule.load_from_checkpoint(str(ckpt), map_location="cpu").model.float().eval()


def export_onnx(model: nn.Module, out_path: str | Path, input_hw: tuple[int, int] = (720, 1280),
                opset: int = OPSET) -> Path:
    """Export `model` (torchvision Faster R-CNN, with or without depth head) to `out_path`.
    Written to a temp name first, then renamed, so a broken export never looks finished."""
    import onnx

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.onnx")
    wrapper = ExportWrapper(model.cpu().float().eval())
    dummy = torch.rand(3, *input_hw)
    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy,), str(tmp), dynamo=False, opset_version=opset,
                          input_names=[INPUT_NAME], output_names=output_names(model),
                          do_constant_folding=True)
    onnx.checker.check_model(str(tmp))
    tmp.replace(out_path)
    return out_path


def ort_session(path: str | Path, device: str = "cuda"):
    """ONNX Runtime session: CUDA provider (falls back to CPU) or CPU only."""
    import onnxruntime as ort

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                 else ["CPUExecutionProvider"])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=providers)


def run_ort(sess, image: np.ndarray) -> dict[str, np.ndarray]:
    """image float32 [3, H, W] 0-1 -> dict of outputs by name."""
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(names, {INPUT_NAME: image.astype(np.float32)})))


@torch.inference_mode()
def run_torch(model: nn.Module, image: np.ndarray, device: str = "cpu") -> dict[str, np.ndarray]:
    """Same output dict as `run_ort`, from the PyTorch model (fp32, no autocast)."""
    out = model([torch.from_numpy(image).to(device)])[0]
    return {k: v.detach().float().cpu().numpy() if k != "labels" else v.cpu().numpy()
            for k, v in out.items() if k in ("boxes", "scores", "labels", "depth")}


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix of boxes a [n, 4] and b [m, 4]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(-1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def compare_outputs(ref: dict[str, np.ndarray], new: dict[str, np.ndarray],
                    score_min: float = 0.05, iou_min: float = 0.99) -> dict[str, float]:
    """Compare one image's outputs. Boxes with score >= `score_min` in `ref` are matched
    greedily (highest score first) to an unused `new` box of the same label with
    IoU >= `iou_min`. Low-score boxes are left out: tiny float differences can reorder
    them around the top-100 cut and NMS, which does not change any metric that matters.

    Returns: n_ref, n_new (boxes >= score_min), matched (share of ref boxes matched),
    max_box_px, max_score (largest differences over matched pairs), and for depth
    max_depth_rel (max |a - b| / a) and depth_delta1 (share of pixels within 1.25x)."""
    keep_r = ref["scores"] >= score_min
    keep_n = new["scores"] >= score_min
    rb, rs, rl = ref["boxes"][keep_r], ref["scores"][keep_r], ref["labels"][keep_r]
    nb, ns, nl = new["boxes"][keep_n], new["scores"][keep_n], new["labels"][keep_n]
    used = np.zeros(len(nb), bool)
    box_d, score_d, matched = [0.0], [0.0], 0
    if len(rb) and len(nb):
        iou = _iou(rb, nb)
        for i in np.argsort(-rs, kind="stable"):
            cand = np.where(~used & (nl == rl[i]) & (iou[i] >= iou_min))[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                used[j] = True
                matched += 1
                box_d.append(float(np.abs(rb[i] - nb[j]).max()))
                score_d.append(float(abs(rs[i] - ns[j])))
    res = {"n_ref": float(len(rb)), "n_new": float(len(nb)),
           "matched": matched / len(rb) if len(rb) else 1.0,
           "max_box_px": max(box_d), "max_score": max(score_d)}
    if "depth" in ref and "depth" in new:
        a, b = ref["depth"].astype(np.float64), new["depth"].astype(np.float64)
        a_c, b_c = np.clip(a, 0.5, None), np.clip(b, 0.5, None)
        res["max_depth_rel"] = float((np.abs(a - b) / a_c).max())
        res["depth_delta1"] = float((np.maximum(a_c / b_c, b_c / a_c) < 1.25).mean())
    return res


def summarize_parity(rows: pd.DataFrame) -> dict[str, float]:
    """Per-image rows of `compare_outputs` -> one summary (worst case + means)."""
    s = {"images": int(len(rows)), "boxes_ref": int(rows["n_ref"].sum()),
         "boxes_new": int(rows["n_new"].sum()),
         "matched_mean": float(rows["matched"].mean()), "matched_min": float(rows["matched"].min()),
         "max_box_px": float(rows["max_box_px"].max()), "max_score": float(rows["max_score"].max())}
    if "max_depth_rel" in rows:
        s["max_depth_rel"] = float(rows["max_depth_rel"].max())
        s["depth_delta1_min"] = float(rows["depth_delta1"].min())
    return s


# Pass rules for ONNX fp32 vs PyTorch fp32 (DECISIONS.md "Phase 5 step 5 plan").
PARITY_RULES = {"matched_mean": (">=", 0.99), "max_score": ("<=", 1e-3),
                "max_depth_rel": ("<=", 1e-2), "map_abs_diff": ("<=", 1e-3)}


def parity_checks(summary: dict[str, float]) -> pd.DataFrame:
    rows = []
    for key, (op, limit) in PARITY_RULES.items():
        if key not in summary:
            continue
        v = summary[key]
        ok = v >= limit if op == ">=" else v <= limit
        rows.append({"check": key, "value": v, "rule": f"{op} {limit:g}", "pass": bool(ok)})
    return pd.DataFrame(rows)


def outputs_to_rows(name: str, out: dict[str, np.ndarray]) -> pd.DataFrame:
    """One image's outputs -> rows of the predictions table. The model runs at the native
    1280 x 720, so input pixels are native pixels."""
    from perception.eval.coco import IMG_H, IMG_W
    from perception.eval.predictions import MAX_DETS, outputs_to_frame

    t = {k: torch.from_numpy(np.asarray(out[k])) for k in DET_OUTPUTS}
    return outputs_to_frame([name], [t], input_size=(IMG_W, IMG_H), max_dets=MAX_DETS)


def load_image(images_dir: str | Path, name: str) -> np.ndarray:
    """`<images_dir>/<name>.jpg` -> float32 [3, H, W], RGB, 0-1 (what the graph takes)."""
    from PIL import Image

    img = np.asarray(Image.open(Path(images_dir) / f"{name}.jpg").convert("RGB"))
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / 255.0


def parity_run(model: nn.Module, sess, images_dir: str | Path, names: list[str],
               device: str = "cuda", progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                       pd.DataFrame]:
    """PyTorch fp32 and ONNX Runtime on the same images, one at a time.
    Returns (per-image comparison rows, PyTorch prediction rows, ONNX prediction rows)."""
    model = model.float().eval().to(device)
    it = names
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(names, desc="parity")
    rows, p_ref, p_new = [], [], []
    for name in it:
        img = load_image(images_dir, name)
        ref, new = run_torch(model, img, device), run_ort(sess, img)
        rows.append({"image_name": name, **compare_outputs(ref, new)})
        p_ref.append(outputs_to_rows(name, ref))
        p_new.append(outputs_to_rows(name, new))
    return (pd.DataFrame(rows), pd.concat(p_ref, ignore_index=True),
            pd.concat(p_new, ignore_index=True))


def latency_ms(fn, n: int = 50, warmup: int = 10) -> dict[str, float]:
    """p50 / p95 ms of `fn()` (call it n times after warmup; fn must block until done)."""
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)), "n": n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()
    t0 = time.time()
    path = export_onnx(load_checkpoint_model(args.ckpt), args.out, (args.height, args.width))
    print(json.dumps({"onnx": str(path), "mb": round(path.stat().st_size / 2**20, 1),
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
