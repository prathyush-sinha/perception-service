"""Hybrid build: TensorRT for the trunk, PyTorch for the detection heads (Phase 5, step 6 fallback).

TensorRT handles plain conv nets very well but not all of Faster R-CNN's later parts
(proposal NMS, RoIAlign, per-class NMS). Most of the time is spent in the trunk anyway:

    trunk  (ONNX -> TensorRT, fp16 or INT8)   normalize + pad, ResNet-50 + FPN, depth head
    heads  (PyTorch, autocast fp16)           RPN, RoI heads, box post-processing, depth crop

The trunk's outputs stay on the GPU: ONNX Runtime writes them straight into
pre-allocated torch tensors (I/O binding), so nothing is copied through the CPU.
Output = the same dict as the PyTorch model (boxes, scores, labels, depth).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from perception.export.onnx_export import INPUT_NAME, OPSET

FEATURE_KEYS = ["0", "1", "2", "3", "pool"]


class TrunkWrapper(nn.Module):
    """image [3, H, W] 0-1 -> FPN features (5 maps) + log depth [1, 1, H/4, W/4] (padded)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.has_depth = hasattr(model, "depth_head")
        self.eval()

    def forward(self, image: torch.Tensor):
        images, _ = self.model.transform([image])
        feats = self.model.backbone(images.tensors)
        outs = [feats[k] for k in FEATURE_KEYS]
        if self.has_depth:
            outs.append(self.model.depth_head(feats))
        return tuple(outs)


def trunk_output_names(model: nn.Module) -> list[str]:
    return [f"feat_{k}" for k in FEATURE_KEYS] + (["log_depth"] if hasattr(model, "depth_head") else [])


def export_trunk(model: nn.Module, out_path: str | Path, input_hw: tuple[int, int] = (720, 1280),
                 opset: int = OPSET) -> Path:
    import onnx

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.onnx")
    wrapper = TrunkWrapper(model.cpu().float().eval())
    with torch.no_grad():
        torch.onnx.export(wrapper, (torch.rand(3, *input_hw),), str(tmp), dynamo=False,
                          opset_version=opset, input_names=[INPUT_NAME],
                          output_names=trunk_output_names(model), do_constant_folding=True)
    onnx.checker.check_model(str(tmp))
    tmp.replace(out_path)
    return out_path


class HybridRunner:
    """Runs the trunk with an ONNX Runtime session (TensorRT / CUDA / CPU) and the heads
    with the PyTorch model. Call with image float32 [3, H, W] (numpy); returns numpy outputs."""

    def __init__(self, model: nn.Module, sess, device: str = "cuda", fp16_heads: bool = True,
                 input_hw: tuple[int, int] = (720, 1280)):
        from torchvision.models.detection.image_list import ImageList

        self.model = model.float().eval().to(device)
        self.sess, self.device, self.fp16 = sess, device, fp16_heads and device != "cpu"
        self.names = [o.name for o in sess.get_outputs()]
        self.shapes = {o.name: [int(d) for d in o.shape] for o in sess.get_outputs()}
        self.hw = tuple(input_hw)
        padded = self.shapes["feat_0"][-2:]
        pad_hw = (padded[0] * 4, padded[1] * 4)
        # RPN only reads the padded size, dtype and device of the batch tensor
        self.image_list = ImageList(torch.zeros(1, 3, *pad_hw, device=device), [self.hw])
        self.out = {n: torch.empty(self.shapes[n], dtype=torch.float32, device=device)
                    for n in self.names}
        self.io = None
        if device == "cuda":
            self.io = sess.io_binding()
            for n in self.names:
                t = self.out[n]
                self.io.bind_output(n, "cuda", 0, np.float32, list(t.shape), t.data_ptr())
            self.x = torch.empty(3, *self.hw, dtype=torch.float32, device=device)
            self.io.bind_input(INPUT_NAME, "cuda", 0, np.float32, list(self.x.shape), self.x.data_ptr())

    def _trunk(self, img: np.ndarray) -> dict[str, torch.Tensor]:
        if self.io is not None:
            self.x.copy_(torch.from_numpy(img))
            self.sess.run_with_iobinding(self.io)
            return self.out
        res = self.sess.run(self.names, {INPUT_NAME: img.astype(np.float32)})
        return {n: torch.from_numpy(r).to(self.device) for n, r in zip(self.names, res)}

    def trunk(self, img: np.ndarray) -> dict[str, torch.Tensor]:
        """Trunk only (image copied to the GPU, TensorRT / ORT run); outputs stay on the device."""
        return self._trunk(img)

    @torch.inference_mode()
    def __call__(self, img: np.ndarray) -> dict[str, np.ndarray]:
        return self.heads(self._trunk(img))

    @torch.inference_mode()
    def heads(self, t: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """RPN + RoI heads + post-processing + depth crop on the trunk outputs -> numpy."""
        from collections import OrderedDict

        from perception.models.depth_head import MAX_DEPTH_M, _crop_resize

        feats = OrderedDict((k, t[f"feat_{k}"]) for k in FEATURE_KEYS)
        m = self.model
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            proposals, _ = m.rpn(self.image_list, feats)
            det, _ = m.roi_heads(feats, proposals, self.image_list.image_sizes)
        det = m.transform.postprocess(det, self.image_list.image_sizes, [self.hw])[0]
        out = {k: (v.float() if v.is_floating_point() else v).cpu().numpy()
               for k, v in det.items() if k in ("boxes", "scores", "labels")}
        if "log_depth" in t:
            log_d = _crop_resize(t["log_depth"], self.image_list.image_sizes, m.depth_out_hw)
            out["depth"] = log_d.float().exp().clamp(max=MAX_DEPTH_M)[0, 0].cpu().numpy()
        return out
