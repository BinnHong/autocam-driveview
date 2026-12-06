"""Local inference for holes in the display image."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

from driveview.paths import MODEL_DIR

MODEL = MODEL_DIR / "lama-fp32.onnx"


@lru_cache(maxsize=1)
def session():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), opt, providers=["CPUExecutionProvider"])


def complete_image(rgb, missing):
    image = np.clip(rgb, 0, 255).astype("u1")
    if not MODEL.is_file() or not 0.005 < missing.mean() < 0.82:
        return image
    mask = maximum_filter(missing, size=3)
    small_rgb = (
        np.asarray(Image.fromarray(image).resize((512, 512), Image.Resampling.BILINEAR))
        .transpose(2, 0, 1)[None]
        .astype("f4")
        / 255
    )
    small_mask = (
        np.asarray(
            Image.fromarray(mask.astype("u1") * 255).resize(
                (512, 512), Image.Resampling.BOX
            )
        )
        > 40
    )
    m = session()
    pred = m.run(
        None,
        {
            m.get_inputs()[0].name: small_rgb,
            m.get_inputs()[1].name: small_mask[None, None].astype("f4"),
        },
    )[0]
    pred = np.clip(pred[0].transpose(1, 2, 0), 0, 255).astype("u1")
    fill = np.asarray(
        Image.fromarray(pred).resize(
            (rgb.shape[1], rgb.shape[0]), Image.Resampling.BICUBIC
        )
    )
    alpha = gaussian_filter(mask.astype("f4"), 1.1)[:, :, None]
    return (fill * alpha + image * (1 - alpha)).astype("u1")


def fetch_weights():
    download_verified(
        MODEL,
        "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx",
        "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
    )


def download_verified(target, url, digest):
    import hashlib
    import os
    import shutil
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    def verified(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == digest

    if target.is_file() and verified(target):
        return
    target.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not verified(path):
            raise ValueError("Model checksum mismatch")
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    fetch_weights()
    print("LaMa weights verified")
    from driveview.perception.tracking import fetch_weights as fetch_detector

    fetch_detector()
    print("YOLOX-S weights verified")
