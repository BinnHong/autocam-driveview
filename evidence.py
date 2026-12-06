"""Evidence labels stored beside observation-first RGB frames."""

import json

import numpy as np
from PIL import Image

UNKNOWN, PHOTO, EGO, LIDAR, ROAD_PHOTO = range(5)
MATTE = (40, 40, 40)


def evidence_file(source):
    """A declared observed sequence must have a mask even if its folder was lost."""
    folder = source.parent / "evidence"
    path = folder / source.name
    if path.is_file():
        return path
    manifest = source.parent / "sensors.json"
    if folder.exists() or (
        manifest.is_file() and json.loads(manifest.read_text()).get("style") in ("observed", "road")
    ):
        raise ValueError(f"Missing evidence mask for {source.name}")
    return None


def protect_evidence(original, corrected, path):
    """Keep the matte, the synthetic ego overlay and intensity-only returns intact."""
    with Image.open(path) as mask:
        labels = np.asarray(mask)
    if labels.dtype != np.uint8 or labels.shape != original.shape[:2] or np.any(labels > ROAD_PHOTO):
        raise ValueError(f"Invalid evidence mask: {path}")
    photographic = (labels == PHOTO) | (labels == ROAD_PHOTO)
    result = np.where(photographic[..., None], corrected, original)
    result[labels == UNKNOWN] = MATTE
    return result
