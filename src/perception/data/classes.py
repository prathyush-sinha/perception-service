"""Target classes for detection (Phase 2, DECISIONS.md "Target classes").

7 road users from the BDD100K box2d categories. IDs start at 1 because
torchvision detectors reserve 0 for background. Traffic light, traffic sign
and train are dropped.
"""

from __future__ import annotations

CLASSES: list[str] = ["car", "truck", "bus", "person", "rider", "bike", "motor"]

CLASS_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: name for name, i in CLASS_TO_ID.items()}
NUM_CLASSES_WITH_BG: int = len(CLASSES) + 1  # for torchvision `num_classes`
