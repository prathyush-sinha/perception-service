"""Create (or update) the Modal secret `perception-service`. Run once on the laptop:

    python modal_app/make_secret.py --remote gdrive:perception-service

It checks that rclone can see the Drive folder, asks for NEON_MLFLOW_URL, NEON_AIRFLOW_URL
(Neon database `airflow`, Phase 7) and an Airflow admin password (none echoed), and stores
five keys in Modal: NEON_MLFLOW_URL, NEON_AIRFLOW_URL, AIRFLOW_ADMIN_PASSWORD,
RCLONE_CONF (your rclone.conf) and DRIVE_REMOTE. `--force` replaces the whole secret, so every
value is asked each time.
The temporary JSON file is deleted right after. Nothing is written to the repo.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import subprocess
import tempfile
from pathlib import Path

SECRET = "perception-service"


def rclone_conf_path() -> Path:
    out = subprocess.run(["rclone", "config", "file"], capture_output=True, text=True,
                         check=True).stdout
    return Path([line for line in out.splitlines() if line.strip()][-1].strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default="gdrive:perception-service",
                    help="rclone path of the Drive folder perception-service")
    args = ap.parse_args()

    listing = subprocess.run(["rclone", "lsf", f"{args.remote}/data/images"],
                             check=False, capture_output=True, text=True)
    if "images_subset.zip" not in listing.stdout:
        raise SystemExit(f"rclone can't see {args.remote}/data/images/images_subset.zip:\n"
                         f"{listing.stderr or listing.stdout}")
    print(f"OK: rclone sees {args.remote}/data/images/images_subset.zip")

    conf = rclone_conf_path().read_text()
    url = getpass.getpass("NEON_MLFLOW_URL (same value as the Colab secret): ").strip()
    if not url.startswith(("postgresql://", "postgres://")):
        raise SystemExit("NEON_MLFLOW_URL should start with postgresql://")
    af_url = getpass.getpass("NEON_AIRFLOW_URL (Neon database 'airflow'): ").strip()
    if not af_url.startswith(("postgresql://", "postgres://")):
        raise SystemExit("NEON_AIRFLOW_URL should start with postgresql://")
    if af_url.split("?")[0].rsplit("/", 1)[-1] != "airflow":
        raise SystemExit("NEON_AIRFLOW_URL should point at the database 'airflow' (…/airflow?…)")
    pw = getpass.getpass("New Airflow admin password (8+ characters): ")
    if len(pw) < 8 or pw != getpass.getpass("Same password again: "):
        raise SystemExit("Airflow password too short or the two entries differ")

    fd, tmp = tempfile.mkstemp(suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"NEON_MLFLOW_URL": url, "NEON_AIRFLOW_URL": af_url,
                       "AIRFLOW_ADMIN_PASSWORD": pw, "RCLONE_CONF": conf,
                       "DRIVE_REMOTE": args.remote}, f)
        subprocess.run(["modal", "secret", "create", SECRET, "--from-json", tmp, "--force"],
                       check=True)
    finally:
        os.remove(tmp)
    print(f"Modal secret '{SECRET}' is ready.")


if __name__ == "__main__":
    main()
