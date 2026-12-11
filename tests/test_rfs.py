"""Tests for A2 repeat-factor sampling (src/perception/data/rfs.py) and its wiring."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from perception.data.rfs import (class_image_freq, class_repeat_factors, image_repeat_factors,
                                 rfs_sampler)
from perception.train.datamodule import BDDDataModule
from perception.train.run import CONFIG_DIR
from torch.utils.data import WeightedRandomSampler


def _boxes():
    # 10 images: all have car; img0 has rider (f=0.1); img1, img2 have bus (f=0.2); img9 empty
    rows = [(f"img{i}", "car") for i in range(9)]
    rows += [("img0", "rider"), ("img1", "bus"), ("img2", "bus"), ("img1", "bus")]
    return pd.DataFrame(rows, columns=["image_name", "category"])


NAMES = [f"img{i}" for i in range(10)]


def test_class_freq_counts_images_not_boxes():
    f = class_image_freq(_boxes(), NAMES)
    assert f["car"] == pytest.approx(0.9)
    assert f["bus"] == pytest.approx(0.2)      # img1 has 2 bus boxes, counted once
    assert f["rider"] == pytest.approx(0.1)
    assert f["motor"] == 0


def test_class_repeat_factors():
    r = class_repeat_factors(class_image_freq(_boxes(), NAMES), t=0.4)
    assert r["car"] == 1.0
    assert r["bus"] == pytest.approx(math.sqrt(2))
    assert r["rider"] == pytest.approx(2.0)
    assert r["motor"] == 1.0                    # absent class: no division by zero
    with pytest.raises(ValueError):
        class_repeat_factors(class_image_freq(_boxes(), NAMES), t=0)


def test_image_repeat_factor_is_max_over_classes():
    r = image_repeat_factors(_boxes(), NAMES, t=0.4)
    assert r[0] == pytest.approx(2.0)           # car + rider -> rider's factor
    assert r[1] == pytest.approx(math.sqrt(2))
    assert r[3] == 1.0
    assert r[9] == 1.0                          # no boxes -> 1


def test_sampler_same_length_and_seeded():
    s1 = rfs_sampler(_boxes(), NAMES, t=0.4, seed=42)
    s2 = rfs_sampler(_boxes(), NAMES, t=0.4, seed=42)
    assert isinstance(s1, WeightedRandomSampler)
    assert len(s1) == len(NAMES)                # same steps per epoch as B1
    assert list(s1) == list(s2)


def test_sampler_oversamples_rare_image():
    s = rfs_sampler(_boxes(), NAMES, t=4.0, seed=0)   # rider r=sqrt(40)=6.3 vs car r=sqrt(4/.9)=2.1
    draws = [i for _ in range(300) for i in s]
    share = draws.count(0) / len(draws)
    w = image_repeat_factors(_boxes(), NAMES, t=4.0)
    assert share == pytest.approx(w[0] / w.sum(), abs=0.02)
    assert share > 1.5 / len(NAMES)


def test_a2_config():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=["experiment=a2_rfs"])
        b1 = compose("train", overrides=["experiment=b1"])
    assert cfg.data.rfs_t == 0.2 and cfg.change == "rfs_t0.2"
    assert list(cfg.data.input_size) == [960, 540] and cfg.train.epochs == 6
    assert b1.data.rfs_t is None


def test_datamodule_uses_sampler_only_with_rfs(fake_project):
    tmp_path, splits, man, img_dir = fake_project
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        base = ["data.input_size=[128,72]", "data.batch_size=2", "data.num_workers=0",
                f"paths.manifest={man}", f"paths.splits={splits}", f"paths.images_dir={img_dir}"]
        cfg_rfs = compose("train", overrides=["experiment=a2_rfs", *base])
        cfg_b1 = compose("train", overrides=["experiment=b1", *base])
    dm = BDDDataModule(cfg_rfs.data, cfg_rfs.paths, seed=42)
    dm.setup()
    loader = dm.train_dataloader()
    assert isinstance(loader.sampler, WeightedRandomSampler)
    assert len(loader.sampler) == len(dm.train_ds)
    imgs, targets = next(iter(loader))
    assert len(imgs) == 2

    dm_b1 = BDDDataModule(cfg_b1.data, cfg_b1.paths, seed=42)
    dm_b1.setup()
    assert dm_b1.train_sampler is None
    assert not isinstance(dm_b1.train_dataloader().sampler, WeightedRandomSampler)
