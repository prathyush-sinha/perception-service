"""Data-quality checks for the BDD100K manifest (Phase 1, step 5).

`run_all` runs the check groups in order. Inside a group every problem is collected,
then the run stops at the first group that failed (raises DataQualityError).
Warnings (e.g. a rare class) are reported but never stop the run.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import pandas as pd

from perception.data.schemas import (
    CATEGORIES,
    SPLITS,
    images_schema,
    objects_schema,
    pa,
)

IMAGE_W, IMAGE_H = 1280, 720  # every BDD100K image is 1280x720

# Agreed thresholds (DECISIONS.md / step 5 thread). Override via run_all(expected=..., limits=...).
EXPECTED = {"train": 70_000, "val": 10_000, "subset": 20_000}
LIMITS = {
    "max_degenerate_share": 0.001,      # <= 0.1% zero-width/height boxes
    "max_out_of_bounds_share": 0.001,   # <= 0.1% non-degenerate boxes outside 1280x720
    "warn_class_share": 0.005,          # warn if a class is < 0.5% of boxes in a split
}


class DataQualityError(Exception):
    """Raised when a check group fails.

    `.problems` lists every problem in that group; `.report` holds what was found so far
    (e.g. `.report.tables["schema_failures_objects"]`)."""

    def __init__(self, group: str, problems: list[str], report: Report | None = None):
        self.group, self.problems, self.report = group, problems, report
        super().__init__(f"[{group}] {len(problems)} problem(s):\n  - " + "\n  - ".join(problems))


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


# ---------------------------------------------------------------- check groups
# Each returns a list of problems (empty = pass) and may add stats/warnings to the report.

def check_schemas(images: pd.DataFrame, objects: pd.DataFrame, report: Report):
    """Validate both tables. Returns (problems, validated images, validated objects)."""
    problems, out = [], []
    for schema, df in [(images_schema, images), (objects_schema, objects)]:
        try:
            out.append(schema.validate(df, lazy=True))  # collect every failure, don't stop at one
        except pa.errors.SchemaErrors as err:
            fc = err.failure_cases
            summary = (fc.groupby(["column", "check"], dropna=False).size()
                         .reset_index(name="n_failures"))
            report.tables[f"schema_failures_{schema.name}"] = fc
            for row in summary.itertuples(index=False):
                problems.append(f"{schema.name}.{row.column}: {row.check} "
                                f"({row.n_failures:,} failing rows)")
            out.append(df)
    return problems, out[0], out[1]


def check_counts(images, objects, report, expected=EXPECTED):
    problems = []
    per_split = images["split"].value_counts().to_dict()
    for split in SPLITS:
        got, want = per_split.get(split, 0), expected[split]
        if got != want:
            problems.append(f"images in {split}: {got:,}, expected {want:,}")
    subset = int(images["in_subset_20k"].sum())
    if subset != expected["subset"]:
        problems.append(f"in_subset_20k images: {subset:,}, expected {expected['subset']:,}")
    report.stats.update({"images": len(images), "objects": len(objects), "subset": subset})
    return problems


def check_boxes(objects, report, limits=LIMITS):
    problems = []
    n = len(objects)
    n_degen = int(objects["is_degenerate"].sum())
    clean = objects[~objects["is_degenerate"]]
    oob = ((clean["x1"] < 0) | (clean["y1"] < 0)
           | (clean["x2"] > IMAGE_W) | (clean["y2"] > IMAGE_H))
    n_oob = int(oob.sum())
    report.stats.update({"degenerate": n_degen, "degenerate_share": n_degen / max(n, 1),
                         "out_of_bounds": n_oob, "out_of_bounds_share": n_oob / max(len(clean), 1)})
    if n_oob:
        report.tables["out_of_bounds_sample"] = clean[oob].head(50)
    if n_degen / max(n, 1) > limits["max_degenerate_share"]:
        problems.append(f"degenerate boxes {n_degen:,} of {n:,} ({n_degen / n:.3%}) "
                        f"> {limits['max_degenerate_share']:.1%}")
    if n_oob / max(len(clean), 1) > limits["max_out_of_bounds_share"]:
        problems.append(f"out-of-bounds boxes {n_oob:,} of {len(clean):,} "
                        f"({n_oob / len(clean):.3%}) > {limits['max_out_of_bounds_share']:.1%}")
    return problems


def check_labels(images, objects, report):
    """Missing labels: orphan boxes, split mismatches, per-image counts out of sync."""
    problems = []
    img = images.set_index("image_name")

    orphans = ~objects["image_name"].isin(img.index)
    if orphans.any():
        problems.append(f"{int(orphans.sum()):,} boxes whose image_name is not in images")

    split_of_image = objects["image_name"].map(img["split"])
    bad_split = (~orphans) & (objects["split"].astype(str) != split_of_image.astype(str))
    if bad_split.any():
        problems.append(f"{int(bad_split.sum()):,} boxes with a split different from their image")

    clean = objects[~objects["is_degenerate"]]
    counts = pd.DataFrame({"n_objects": clean.groupby("image_name").size()})
    for c in ["car", "person", "rider"]:
        counts[f"n_{c}"] = (clean["category"] == c).groupby(clean["image_name"]).sum()
    counts = counts.reindex(img.index, fill_value=0)
    for col in counts.columns:
        diff = int((counts[col].astype("int64") != img[col].astype("int64")).sum())
        if diff:
            problems.append(f"{col} differs from the box table for {diff:,} images")

    zero = int((img["n_objects"] == 0).sum())
    report.stats["images_without_boxes"] = zero
    if zero:
        report.warnings.append(f"{zero:,} images have no (clean) boxes")
    return problems


def check_class_balance(objects, report, limits=LIMITS):
    problems = []
    clean = objects[~objects["is_degenerate"]]
    counts = (pd.crosstab(clean["category"].astype(str), clean["split"].astype(str))
                .reindex(index=CATEGORIES, columns=SPLITS, fill_value=0))
    share = counts / counts.sum()
    table = counts.join(share.add_suffix("_share")).sort_values(SPLITS[0], ascending=False)
    report.tables["class_balance"] = table
    for split in SPLITS:
        for cat in CATEGORIES:
            if counts.loc[cat, split] == 0:
                problems.append(f"class '{cat}' has no boxes in {split}")
            elif share.loc[cat, split] < limits["warn_class_share"]:
                report.warnings.append(f"rare class '{cat}' in {split}: "
                                       f"{counts.loc[cat, split]:,} boxes "
                                       f"({share.loc[cat, split]:.2%})")
    return problems


# ---------------------------------------------------------------- runner

def run_all(images: pd.DataFrame, objects: pd.DataFrame,
            expected: dict | None = None, limits: dict | None = None,
            verbose: bool = True) -> Report:
    """Run every group in order; raise DataQualityError at the first failing group."""
    expected = {**EXPECTED, **(expected or {})}
    limits = {**LIMITS, **(limits or {})}
    report = Report()

    # Group 1 also coerces dtypes (e.g. split comes back from Parquet as category),
    # so the later groups run on the validated frames.
    problems, images, objects = check_schemas(images, objects, report)
    _finish("schema", problems, report, verbose)

    groups = [
        ("counts", lambda: check_counts(images, objects, report, expected)),
        ("boxes", lambda: check_boxes(objects, report, limits)),
        ("labels", lambda: check_labels(images, objects, report)),
        ("class_balance", lambda: check_class_balance(objects, report, limits)),
    ]
    for name, fn in groups:
        _finish(name, fn(), report, verbose)
    for w in report.warnings:
        warnings.warn(w, stacklevel=2)
    return report


def _finish(name: str, problems: list[str], report: Report, verbose: bool) -> None:
    if problems:
        if verbose:
            print(f"FAIL  {name}")
        raise DataQualityError(name, problems, report)
    report.passed.append(name)
    if verbose:
        print(f"PASS  {name}")
