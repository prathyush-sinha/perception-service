"""Smaller image zip for training and eval (Phase 2, step 1).

Copies only the images we need (20k subset + eval-only hard cases) out of
`bdd100k_images_100k.zip` into one flat, uncompressed zip:

    images/<image_name>.jpg

plus a JSON index (image list, count, sha256 of the zip) so the zip can be
checked and rebuilt from `splits.parquet` + `hard_cases.parquet`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

ARCNAME_DIR = "images"


def needed_images(splits_path: str | Path, hard_cases_path: str | Path) -> list[str]:
    """Sorted, de-duplicated image names from the splits and the hard-case set."""
    splits = pd.read_parquet(splits_path, columns=["image_name"])
    hard = pd.read_parquet(hard_cases_path, columns=["image_name"])
    return sorted(set(splits["image_name"]) | set(hard["image_name"]))


def index_source_zip(zf: zipfile.ZipFile) -> dict[str, str]:
    """Map image stem (manifest `image_name`, no .jpg) -> member path in the source zip."""
    index: dict[str, str] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename)
        if p.suffix.lower() != ".jpg" or p.name.startswith("._"):
            continue
        # The 100k zip has train/val/test folders; names are unique across them.
        index.setdefault(p.stem, info.filename)
    return index


def build_subset_zip(src_zip: str | Path, names: list[str], out_zip: str | Path) -> dict:
    """Write `out_zip` with every image in `names`. Raises if any image is missing."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src_zip) as src:
        index = index_source_zip(src)
        missing = [n for n in names if n not in index]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images not in {src_zip}, e.g. {missing[:5]}")
        # JPEGs barely compress: ZIP_STORED keeps unzip fast on Colab.
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as dst:
            for name in names:
                dst.writestr(f"{ARCNAME_DIR}/{name}.jpg", src.read(index[name]))
    return {"images": len(names), "bytes": out_zip.stat().st_size}


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_index(out_zip: str | Path, names: list[str], index_path: str | Path) -> dict:
    index = {
        "zip": Path(out_zip).name,
        "layout": f"{ARCNAME_DIR}/<image_name>.jpg",
        "images": len(names),
        "bytes": Path(out_zip).stat().st_size,
        "sha256": sha256(out_zip),
        "image_names": names,
    }
    Path(index_path).write_text(json.dumps(index, indent=1) + "\n")
    return index


def verify_zip(out_zip: str | Path, index_path: str | Path, check_hash: bool = True) -> None:
    """Check that the zip matches its index (member list, and sha256 if asked)."""
    index = json.loads(Path(index_path).read_text())
    with zipfile.ZipFile(out_zip) as zf:
        members = sorted(PurePosixPath(n).stem for n in zf.namelist() if n.endswith(".jpg"))
    if members != index["image_names"]:
        raise ValueError(f"zip has {len(members)} images, index lists {index['images']}")
    if check_hash and sha256(out_zip) != index["sha256"]:
        raise ValueError("sha256 does not match the index")


def ensure_local_images(
    drive_zip: str | Path, index_path: str | Path, local_root: str | Path = "/content/local"
) -> Path:
    """Copy the subset zip from Drive to local disk, check it and unzip it, once per
    session. Returns the folder with `<image_name>.jpg` files. Skips work already done."""
    import shutil

    local_root = Path(local_root)
    images_dir = local_root / ARCNAME_DIR
    expected = json.loads(Path(index_path).read_text())["images"]
    if images_dir.exists() and sum(1 for _ in images_dir.glob("*.jpg")) == expected:
        return images_dir
    local_root.mkdir(parents=True, exist_ok=True)
    local_zip = local_root / Path(drive_zip).name
    if not local_zip.exists():
        shutil.copy(drive_zip, local_zip)
    verify_zip(local_zip, index_path)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(local_root)
    n = sum(1 for _ in images_dir.glob("*.jpg"))
    if n != expected:
        raise RuntimeError(f"unzipped {n} images, index says {expected}")
    return images_dir
