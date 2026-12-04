"""Prepare the pinned Cosmos source and Fixer V2 weights for local CPU inference."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
REVISION = "ca20a25b55baa15dfc557db4c9b99168da8c2e14"
WHEEL_SHA = "e1abd1fe85a4550a8259551cd38a3ecb1e2a8c4da4280a3813919ded261d074a"
WEIGHTS = {
    "base/tokenizer_fast.pth": "6a667c56e9f04022a90966e8715935a83e2cd1ecf8a433db6b1e3ce56ae40282",
    "pretrained/pretrained_fixer.pkl": "9d37e016764ca991d1b2b75cd2893564b2a3a57ba5d8363442e5cb2ea37cd079",
}


def prepare_cosmos(local_wheel):
    if local_wheel:
        wheel = local_wheel.read_bytes()
    else:
        with urlopen(
            "https://pypi.org/pypi/cosmos-predict2/1.0.9/json", timeout=60
        ) as response:
            release = json.load(response)
        artifact = next(f for f in release["urls"] if f["filename"].endswith(".whl"))
        with urlopen(artifact["url"], timeout=120) as response:
            wheel = response.read()
    if hashlib.sha256(wheel).hexdigest() != WHEEL_SHA:
        raise ValueError("Cosmos wheel checksum mismatch")
    with ZipFile(io.BytesIO(wheel)) as archive:
        for name in (
            "cosmos_predict2/__init__.py",
            "cosmos_predict2/module/__init__.py",
            "cosmos_predict2/models/text2image_dit.py",
            "cosmos_predict2/module/denoiser_scaling.py",
        ):
            target = ROOT / "cosmos" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    subprocess.run([sys.executable, str(ROOT / "adapt.py")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument(
        "--cosmos-wheel", type=Path, help="Optional local copy of the pinned wheel"
    )
    args = parser.parse_args()
    prepare_cosmos(args.cosmos_wheel)
    for name, expected in WEIGHTS.items():
        path = args.weights_dir / name
        if not path.is_file():
            path = Path(
                hf_hub_download(
                    "nvidia/Fixer", name, revision=REVISION, local_dir=args.weights_dir
                )
            )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Fixer checksum mismatch: {path}")
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
