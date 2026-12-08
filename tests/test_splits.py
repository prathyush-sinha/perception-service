"""Fake-data tests for step 6 splits and hard-case set. Run on the laptop: pytest -q"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from perception.data.hard_cases import TAGS, make_hard_cases, per_image_box_stats, small_object_p90
from perception.data.splits import SplitError, check_splits, make_splits, strata_table

PARAMS = {"cap_per_tag": 5, "min_small_objects": 3, "min_occluded_share": 0.7,
          "min_boxes_for_occlusion": 2}


def fake_manifest(n=400, seed=0):
    """n images (80% BDD train, 20% BDD val); half of each in the subset; random boxes."""
    rng = np.random.default_rng(seed)
    img = pd.DataFrame({
        "image_name": [f"{i:08x}-{i:08x}" for i in range(n)],
        "split": np.where(np.arange(n) < n * 0.8, "train", "val"),
        "weather": rng.choice(["clear", "rainy", "snowy", "foggy", "undefined"], n,
                              p=[.6, .2, .1, .05, .05]),
        "scene": rng.choice(["city street", "highway", "tunnel"], n, p=[.6, .3, .1]),
        "timeofday": rng.choice(["daytime", "night", "dawn/dusk"], n, p=[.5, .4, .1]),
        "n_rider": rng.choice([0, 0, 0, 1, 2], n),
    })
    img["in_subset_20k"] = np.arange(n) % 2 == 0
    rows = []
    for name in img["image_name"]:
        for j in range(int(rng.integers(1, 8))):
            rows.append({"image_name": name, "size_bucket": rng.choice(["small", "medium", "large"]),
                         "occluded": rng.choice([True, False, None]), "is_degenerate": j == 7})
    obj = pd.DataFrame(rows)
    obj["occluded"] = obj["occluded"].astype("boolean")
    return img, obj


@pytest.fixture
def data():
    img, obj = fake_manifest()
    return img, obj, make_splits(img, val_size=30, seed=42)


def test_split_sizes_and_sources(data):
    img, _, s = data
    sub = img[img["in_subset_20k"]]
    assert len(s) == len(sub)
    assert (s["split"] == "val").sum() == 30
    assert (s["split"] == "test").sum() == (sub["split"] == "val").sum()
    assert set(s.loc[s["split"] == "test", "bdd_split"]) == {"val"}
    assert set(s.loc[s["split"] != "test", "bdd_split"]) == {"train"}
    assert not s["image_name"].duplicated().any()


def test_splits_reproducible_and_order_independent(data):
    img, _, s = data
    shuffled = img.sample(frac=1, random_state=7)
    pd.testing.assert_frame_equal(s, make_splits(shuffled, val_size=30, seed=42))
    other = make_splits(img, val_size=30, seed=1)
    assert set(other.query("split == 'val'").image_name) != set(s.query("split == 'val'").image_name)


def test_val_mirrors_train_strata(data):
    s = data[2]
    pool = s[s["bdd_split"] == "train"]
    fair = pool["stratum"].value_counts() / len(pool) * 30
    got = s[s["split"] == "val"]["stratum"].value_counts().reindex(fair.index, fill_value=0)
    # largest-remainder allocation: every stratum within one image of its fair share
    assert ((got - fair).abs() < 1).all()
    assert set(strata_table(s).columns) == {"train", "val", "test"}


def test_val_size_too_big_raises():
    img, _ = fake_manifest()
    with pytest.raises(SplitError):
        make_splits(img, val_size=10_000)


def test_check_splits_catches_leak(data):
    s = data[2].copy()
    s.loc[s.index[0], "bdd_split"] = "val"   # a BDD-val image sneaks into train/val
    with pytest.raises(SplitError):
        check_splits(s, n_subset=len(s), val_size=30)


def test_hard_cases_never_in_train_or_val(data):
    img, obj, s = data
    hard = make_hard_cases(img, obj, s, PARAMS, seed=42)
    used = set(s.loc[s["split"].isin(["train", "val"]), "image_name"])
    assert not hard["image_name"].isin(used).any()
    assert set(hard["source"]) <= {"test", "outside_subset"}
    assert (hard["n_tags"] >= 1).all()
    assert list(hard.columns) == ["image_name", "source", *TAGS, "n_tags"]


def test_hard_case_cap_and_reproducible(data):
    img, obj, s = data
    hard = make_hard_cases(img, obj, s, PARAMS, seed=42)
    assert len(hard) <= PARAMS["cap_per_tag"] * len(TAGS)
    pd.testing.assert_frame_equal(hard, make_hard_cases(img, obj, s, PARAMS, seed=42))


def test_box_stats_skip_degenerate_and_null_occlusion():
    obj = pd.DataFrame({
        "image_name": ["a"] * 4,
        "size_bucket": ["small", "small", "large", "small"],
        "occluded": pd.array([True, None, True, False], dtype="boolean"),
        "is_degenerate": [False, False, False, True],
    })
    st = per_image_box_stats(obj).set_index("image_name").loc["a"]
    assert st["n_small"] == 2                      # degenerate small box not counted
    assert st["n_occ_known"] == 2
    assert st["occluded_share"] == pytest.approx(1.0)


def test_small_object_p90(data):
    img, obj, _ = data
    p90 = small_object_p90(img, per_image_box_stats(obj))
    assert 0 <= p90 <= 7


def test_stage_end_to_end(tmp_path, monkeypatch):
    img, obj = fake_manifest()
    m = tmp_path / "manifest"
    (m / "images").mkdir(parents=True)
    (m / "objects").mkdir()
    img.to_parquet(m / "images" / "part-0.parquet", index=False)
    obj.to_parquet(m / "objects" / "part-0.parquet", index=False)
    params = {"seed": 42, "manifest_dir": str(m), "splits": {"val_size": 30},
              "hard_cases": PARAMS,
              "outputs": {"splits": "data/splits/splits.parquet",
                          "hard_cases": "data/hard_cases/hard_cases.parquet",
                          "summary": "reports/step6_summary.json"}}
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    monkeypatch.chdir(tmp_path)

    from perception.data.make_splits import main
    summary = main("params.yaml")
    assert summary["splits"]["val"] == 30
    assert json.loads((tmp_path / "reports/step6_summary.json").read_text()) == summary
    assert len(pd.read_parquet(tmp_path / "data/splits/splits.parquet")) == img["in_subset_20k"].sum()
