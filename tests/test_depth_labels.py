"""Tests for depth pseudo-label shards (no GPU, no teacher download)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image

from perception.depth.pseudo_labels import (make_shard, run_shards, save_shard, shard_names,
                                            shard_ok, shard_path, shard_stats, shards_todo,
                                            write_meta)
from perception.depth.teacher import predict_depth

HW = (9, 16)


def fake_predict(images):
    # depth = mean pixel value of each image, so we can check the order is kept
    return np.stack([np.full(HW, np.asarray(im, dtype=np.float32).mean()) for im in images])


@pytest.fixture
def images(tmp_path):
    d = tmp_path / "images"
    d.mkdir()
    names = [f"img{i:02d}" for i in range(7)]
    for i, n in enumerate(names):
        Image.new("RGB", (32, 18), (i * 10,) * 3).save(d / f"{n}.jpg", quality=100)
    return d, names


def test_shard_names():
    s = shard_names([str(i) for i in range(7)], shard_size=3)
    assert [len(x) for x in s] == [3, 3, 1] and s[2] == ["6"]


def test_make_shard_keeps_order(images):
    d, names = images
    depth = make_shard(fake_predict, d, names, batch_size=3, num_workers=0)
    assert depth.shape == (7, *HW) and depth.dtype == np.float16
    assert np.allclose(depth[:, 0, 0], [i * 10 for i in range(7)], atol=1.5)


def test_save_and_validate(tmp_path):
    names = ["a", "b"]
    save_shard(tmp_path, 0, names, np.ones((2, *HW)))
    p = shard_path(tmp_path, 0)
    assert p.name == "shard_000.npz" and not list(tmp_path.glob("*.tmp*"))
    assert shard_ok(p, names, HW)
    assert not shard_ok(p, ["a", "c"], HW)          # wrong names
    assert not shard_ok(p, names, (180, 320))      # wrong size
    assert not shard_ok(shard_path(tmp_path, 1), names, HW)
    p.write_bytes(b"broken")                        # half-written / corrupt file
    assert not shard_ok(p, names, HW)


def test_nan_shard_is_not_ok(tmp_path):
    d = np.ones((1, *HW)); d[0, 0, 0] = np.nan
    save_shard(tmp_path, 0, ["a"], d)
    assert not shard_ok(shard_path(tmp_path, 0), ["a"], HW)


def test_todo_skips_done_and_splits_sessions(tmp_path):
    shards = shard_names([str(i) for i in range(10)], shard_size=2)   # 5 shards
    save_shard(tmp_path, 2, shards[2], np.ones((2, *HW)))
    assert shards_todo(tmp_path, shards, hw=HW) == [0, 1, 3, 4]
    assert shards_todo(tmp_path, shards, session=0, n_sessions=2, hw=HW) == [0, 4]
    assert shards_todo(tmp_path, shards, session=1, n_sessions=2, hw=HW) == [1, 3]


def test_run_shards_resume(images, tmp_path):
    d, names = images
    out = tmp_path / "labels"
    out.mkdir()
    shards = shard_names(names, shard_size=3)
    calls = []

    def counting(ims):
        calls.append(len(ims))
        return fake_predict(ims)

    assert run_shards(counting, d, out, shards, shards_todo(out, shards, hw=HW), num_workers=0,
                      log=lambda s: None) == [0, 1, 2]
    assert sum(calls) == 7
    assert shards_todo(out, shards, hw=HW) == []    # re-run has nothing left
    st = shard_stats(shard_path(out, 0), cap_m=15)
    assert st["images"] == 3 and 0 <= st["share_px_at_cap"] <= 1


def test_write_meta_refuses_other_settings(tmp_path):
    meta = {"model": "large", "label_hw": [180, 320], "images": 7}
    write_meta(tmp_path, meta)
    write_meta(tmp_path, meta)                      # same settings: fine
    assert json.loads((tmp_path / "labels.json").read_text())["images"] == 7
    with pytest.raises(ValueError, match="other settings"):
        write_meta(tmp_path, {**meta, "label_hw": [360, 640]})


def test_predict_depth_downsizes_with_antialias():
    class Proc:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros(len(images), 3, 8, 8)}

    class Model(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def forward(self, pixel_values):
            d = torch.zeros(pixel_values.shape[0], 36, 64)
            d[:, :, ::4] = 40.0                     # thin stripes, 1 px wide

            class O:
                predicted_depth = d
            return O()

    out = predict_depth(Model(), Proc(), [None], out_hw=(9, 16))
    assert out.shape == (1, 9, 16)
    assert out.mean() == pytest.approx(10.0, rel=0.05)   # stripes averaged, not lost
