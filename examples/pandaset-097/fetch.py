"""Fetch the exact PandaSet inputs for the redistributable urban example."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from huggingface_hub import HfFileSystem

REVISION = "e2e123aea3b3132c67f4b395ec6120f63e190271"
ARCHIVE = f"datasets/georghess/pandaset@{REVISION}/pandaset.zip"
PREFIX = "pandaset/097/"


def fetch_folder(output, members):
    missing = {}
    for name, digest in members:
        dest = output / name
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        missing[name] = digest
    if not missing:
        return
    fs = HfFileSystem()
    with (
        fs.open(ARCHIVE, "rb", block_size=4 * 1024**2) as remote,
        ZipFile(remote) as archive,
    ):
        for name in sorted(
            missing, key=lambda n: archive.getinfo(PREFIX + n).header_offset
        ):
            content = archive.read(PREFIX + name)
            if hashlib.sha256(content).hexdigest() != missing[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            dest = output / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as temp:
                temp.write(content)
                temp.close()
                Path(temp.name).replace(dest)
    print(
        f"Verified {len(missing)} files in {output / Path(next(iter(missing))).parent}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for sequence 097")
    args = parser.parse_args()
    files = json.loads(Path(__file__).with_name("inputs.json").read_text())
    groups = {}
    for name, digest in files.items():
        groups.setdefault(Path(name).parent, []).append((name, digest))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda group: fetch_folder(args.output, group), groups.values()))


if __name__ == "__main__":
    main()
