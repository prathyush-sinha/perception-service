"""Fake-data tests for the step 5 schemas and checks. Run on the laptop: pytest -q"""

import numpy as np
import pandas as pd
import pytest

from perception.data.checks import DataQualityError, run_all
from perception.data.schemas import CATEGORIES

EXPECTED = {"train": 4, "val": 2, "subset": 3}


def make_manifest():
    """6 images (4 train, 2 val); every class present in both splits; one degenerate box."""
    names = [f"img{i}" for i in range(6)]
    split = ["train"] * 4 + ["val"] * 2
    rows = []
    for i, (name, s) in enumerate(zip(names, split)):
        cats = CATEGORIES if i in (0, 4) else ["car", "person"]
        for j, cat in enumerate(cats):
            x1, y1 = 10.0 * j, 5.0 * j
            w, h = 20.0 + 10 * j, 15.0 + 10 * j
            rows.append({"image_name": name, "split": s, "object_id": i * 100 + j,
                         "category": cat, "x1": x1, "y1": y1, "x2": x1 + w, "y2": y1 + h,
                         "occluded": bool(j % 2), "truncated": False,
                         "traffic_light_color": "green" if cat == "traffic light" else None})
    # one degenerate box (zero width) on img1
    rows.append({"image_name": "img1", "split": "train", "object_id": 199, "category": "car",
                 "x1": 50.0, "y1": 50.0, "x2": 50.0, "y2": 80.0, "occluded": None,
                 "truncated": None, "traffic_light_color": None})
    obj = pd.DataFrame(rows)
    obj["width"] = obj["x2"] - obj["x1"]
    obj["height"] = obj["y2"] - obj["y1"]
    obj["area"] = obj["width"] * obj["height"]
    obj["size_bucket"] = np.select([obj["area"] < 32 ** 2, obj["area"] <= 96 ** 2],
                                   ["small", "medium"], "large")
    obj["is_degenerate"] = (obj["width"] <= 0) | (obj["height"] <= 0)

    clean = obj[~obj["is_degenerate"]]
    img = pd.DataFrame({"image_name": names, "split": split, "weather": "clear",
                        "scene": "city street", "timeofday": "daytime"})
    img.loc[5, "weather"] = "undefined"           # "undefined" is a valid value
    img["n_objects"] = img["image_name"].map(clean.groupby("image_name").size()).fillna(0)
    for c in ["car", "person", "rider"]:
        img[f"n_{c}"] = img["image_name"].map(
            (clean["category"] == c).groupby(clean["image_name"]).sum()).fillna(0)
    img["in_subset_20k"] = [True, False, True, False, True, False]
    # Parquet partition column comes back as category: mimic that
    img["split"] = img["split"].astype("category")
    obj["split"] = obj["split"].astype("category")
    return img, obj


# Generous limits so the tiny fixture's single degenerate box is allowed.
LIMITS = {"max_degenerate_share": 0.1, "max_out_of_bounds_share": 0.0, "warn_class_share": 0.0}


def run(img, obj, **kw):
    return run_all(img, obj, expected=EXPECTED, limits={**LIMITS, **kw}, verbose=False)


def test_clean_manifest_passes():
    img, obj = make_manifest()
    report = run(img, obj)
    assert report.passed == ["schema", "counts", "boxes", "labels", "class_balance"]
    assert report.stats["degenerate"] == 1
    assert "class_balance" in report.tables


def fails(img, obj, group, text, **kw):
    with pytest.raises(DataQualityError) as e:
        run(img, obj, **kw)
    assert e.value.group == group, e.value
    assert any(text in p for p in e.value.problems), e.value.problems


def test_unknown_category():
    img, obj = make_manifest()
    obj.loc[0, "category"] = "unicorn"
    fails(img, obj, "schema", "category")


def test_bad_weather_value_and_null():
    img, obj = make_manifest()
    img.loc[0, "weather"] = "sunny"
    img.loc[1, "scene"] = None
    with pytest.raises(DataQualityError) as e:
        run(img, obj)
    text = " ".join(e.value.problems)
    assert "weather" in text and "scene" in text  # lazy: both reported in one run


def test_duplicate_object_id():
    img, obj = make_manifest()
    obj.loc[1, "object_id"] = obj.loc[0, "object_id"]
    fails(img, obj, "schema", "unique")


def test_width_out_of_sync():
    img, obj = make_manifest()
    obj.loc[0, "width"] += 5
    fails(img, obj, "schema", "width_eq_x2_minus_x1")


def test_wrong_size_bucket():
    img, obj = make_manifest()
    obj.loc[0, "size_bucket"] = "large"
    fails(img, obj, "schema", "size_bucket_matches_area")


def test_degenerate_flag_out_of_sync():
    img, obj = make_manifest()
    obj.loc[obj["object_id"] == 199, "is_degenerate"] = False
    fails(img, obj, "schema", "is_degenerate_matches_width_height")


def test_wrong_split_count():
    img, obj = make_manifest()
    with pytest.raises(DataQualityError) as e:
        run_all(img, obj, expected={**EXPECTED, "train": 5}, limits=LIMITS, verbose=False)
    assert e.value.group == "counts"
    assert "images in train: 4, expected 5" in e.value.problems


def test_degenerate_share_over_limit():
    img, obj = make_manifest()
    fails(img, obj, "boxes", "degenerate boxes", max_degenerate_share=0.001)


def test_out_of_bounds_box():
    img, obj = make_manifest()
    obj.loc[0, ["x2", "width"]] = [1300.0, 1300.0 - obj.loc[0, "x1"]]
    obj.loc[0, "area"] = obj.loc[0, "width"] * obj.loc[0, "height"]
    obj.loc[0, "size_bucket"] = "large"
    fails(img, obj, "boxes", "out-of-bounds")


def test_orphan_box():
    img, obj = make_manifest()
    obj.loc[0, "image_name"] = "ghost"
    fails(img, obj, "labels", "not in images")


def test_n_objects_mismatch():
    img, obj = make_manifest()
    img.loc[2, "n_objects"] = 99
    fails(img, obj, "labels", "n_objects differs")


def test_missing_class_in_split():
    img, obj = make_manifest()
    obj = obj[~((obj["category"] == "train") & (obj["split"] == "val"))]
    img.loc[4, "n_objects"] -= 1  # keep the per-image count in sync
    fails(img, obj, "class_balance", "'train' has no boxes in val")


def test_rare_class_warns_only():
    img, obj = make_manifest()
    with pytest.warns(UserWarning, match="rare class"):
        run(img, obj, warn_class_share=0.08)  # rare classes are 1/16 = 6.25%
