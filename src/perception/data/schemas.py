"""Pandera schemas for the BDD100K Parquet manifest (Phase 1, step 5).

Row-level rules live here: dtypes, nulls, allowed values, uniqueness and
per-row consistency (width/height/area/size_bucket/is_degenerate).
Whole-table rules (shares, counts, joins) live in `checks.py`.
"""

from __future__ import annotations

try:  # pandera >= 0.24 wants the pandas API imported from pandera.pandas
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa

# Allowed values in the original BDD100K "Labels" release. "undefined" is a real label value.
SPLITS = ["train", "val"]
CATEGORIES = [
    "car", "traffic sign", "traffic light", "person", "truck",
    "bus", "bike", "rider", "motor", "train",
]
WEATHER = ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined"]
SCENE = ["city street", "highway", "residential", "parking lot", "tunnel", "gas stations", "undefined"]
TIMEOFDAY = ["daytime", "night", "dawn/dusk", "undefined"]
TRAFFIC_LIGHT_COLORS = ["red", "green", "yellow", "none"]
SIZE_BUCKETS = ["small", "medium", "large"]

# COCO pixel-area thresholds (DECISIONS.md: small < 32², medium 32²-96², large > 96²)
SMALL_MAX, MEDIUM_MAX = 32 ** 2, 96 ** 2
TOL = 1e-3  # float tolerance for width/height/area recomputation (pixels)

# image_name is the label JSON "name" field: no ".jpg" extension (e.g. "b1c66a42-6f7d68ca").
IMAGE_COLS = ["image_name", "split", "weather", "scene", "timeofday",
              "n_objects", "n_car", "n_person", "n_rider", "in_subset_20k"]
OBJECT_COLS = ["image_name", "split", "object_id", "category", "x1", "y1", "x2", "y2",
               "width", "height", "area", "size_bucket", "occluded", "truncated",
               "traffic_light_color", "is_degenerate"]


def _count(name: str) -> pa.Column:
    return pa.Column("int64", pa.Check.ge(0), name=name, coerce=True)


images_schema = pa.DataFrameSchema(
    name="images",
    columns={
        "image_name": pa.Column(str, pa.Check.str_length(min_value=1), unique=True, coerce=True),
        "split": pa.Column(str, pa.Check.isin(SPLITS), coerce=True),
        "weather": pa.Column(str, pa.Check.isin(WEATHER), coerce=True),
        "scene": pa.Column(str, pa.Check.isin(SCENE), coerce=True),
        "timeofday": pa.Column(str, pa.Check.isin(TIMEOFDAY), coerce=True),
        "n_objects": _count("n_objects"),
        "n_car": _count("n_car"),
        "n_person": _count("n_person"),
        "n_rider": _count("n_rider"),
        "in_subset_20k": pa.Column(bool, coerce=True),
    },
    checks=[
        pa.Check(lambda df: df["n_car"] + df["n_person"] + df["n_rider"] <= df["n_objects"],
                 name="class_counts_le_n_objects"),
    ],
    strict=True,
    ordered=False,
)


def _consistency_checks() -> list[pa.Check]:
    def close(a, b):
        return (a - b).abs() <= TOL

    def bucket(df):
        expected = df["area"].map(
            lambda a: "small" if a < SMALL_MAX else ("medium" if a <= MEDIUM_MAX else "large"))
        return df["size_bucket"] == expected

    return [
        pa.Check(lambda df: close(df["width"], df["x2"] - df["x1"]), name="width_eq_x2_minus_x1"),
        pa.Check(lambda df: close(df["height"], df["y2"] - df["y1"]), name="height_eq_y2_minus_y1"),
        pa.Check(lambda df: close(df["area"], df["width"] * df["height"])
                 | ((df["area"] - df["width"] * df["height"]).abs()
                    <= TOL * df["area"].abs().clip(lower=1)),
                 name="area_eq_width_times_height"),
        pa.Check(bucket, name="size_bucket_matches_area"),
        pa.Check(lambda df: df["is_degenerate"] == ((df["width"] <= 0) | (df["height"] <= 0)),
                 name="is_degenerate_matches_width_height"),
    ]


objects_schema = pa.DataFrameSchema(
    name="objects",
    columns={
        "image_name": pa.Column(str, pa.Check.str_length(min_value=1), coerce=True),
        "split": pa.Column(str, pa.Check.isin(SPLITS), coerce=True),
        "object_id": pa.Column("int64", coerce=True),
        "category": pa.Column(str, pa.Check.isin(CATEGORIES), coerce=True),
        **{c: pa.Column(float, coerce=True) for c in ["x1", "y1", "x2", "y2", "width", "height"]},
        "area": pa.Column(float, coerce=True),
        "size_bucket": pa.Column(str, pa.Check.isin(SIZE_BUCKETS), coerce=True),
        # Original labels leave these out for some objects, so NULL is allowed (as in Neon).
        "occluded": pa.Column("boolean", nullable=True, coerce=True),
        "truncated": pa.Column("boolean", nullable=True, coerce=True),
        "traffic_light_color": pa.Column(str, pa.Check.isin(TRAFFIC_LIGHT_COLORS),
                                         nullable=True, coerce=True),
        "is_degenerate": pa.Column(bool, coerce=True),
    },
    checks=_consistency_checks(),
    unique=["image_name", "object_id"],
    strict=True,
    ordered=False,
)
