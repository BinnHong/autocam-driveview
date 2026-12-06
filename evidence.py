"""Evidence labels stored beside observation-first RGB frames."""

import json

import numpy as np
from PIL import Image

UNKNOWN, PHOTO, EGO, LIDAR, ROAD_PHOTO, NEAR_COMPLETED = range(6)
MATTE = (40, 40, 40)


def evidence_file(source):
    """A declared observed sequence must have a mask even if its folder was lost."""
    folder = source.parent / "evidence"
    path = folder / source.name
    if path.is_file():
        return path
    manifest = source.parent / "sensors.json"
    if folder.exists() or (
        manifest.is_file() and json.loads(manifest.read_text()).get("style") in ("observed", "road", "hybrid")
    ):
        raise ValueError(f"Missing evidence mask for {source.name}")
    return None


def fixer_input(source):
    """Hybrid renders supply the full completed image as inference context."""
    mask = evidence_file(source)
    if mask is not None:
        with Image.open(mask) as image:
            if image.info.get("render_style") == "hybrid":
                context = source.parent / "completion" / source.name
                if not context.is_file():
                    raise ValueError(f"Missing hybrid completion context for {source.name}")
                return context
    return source


def protect_evidence(original, corrected, path):
    with Image.open(path) as mask:
        labels = np.asarray(mask)
        hybrid = mask.info.get("render_style") == "hybrid"
    maximum = NEAR_COMPLETED if hybrid else ROAD_PHOTO
    if labels.dtype != np.uint8 or labels.shape != original.shape[:2] or np.any(labels > maximum):
        raise ValueError(f"Invalid evidence mask: {path}")
    if hybrid:
        editable = (labels == NEAR_COMPLETED) | (labels == EGO)
    else:
        editable = (labels == PHOTO) | (labels == ROAD_PHOTO)
    result = np.where(editable[..., None], corrected, original)
    result[labels == UNKNOWN] = 0 if hybrid else MATTE
    return result
