"""Verify an IconLens model archive and optionally restore a separate copy."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder, files):
    for name, expected in files.items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"Missing or changed file: {path}")
    print(f"Verified {len(files)} files in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--restore", type=Path, help="Extract into a new directory")
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?", args.version):
        parser.error("Expected a model version such as v1.0.0")
    manifest = json.loads((HERE / args.version / "manifest.json").read_text("utf8"))
    archive = args.archive or ROOT / "models/releases" / manifest["archive"]
    if not archive.is_file() or digest(archive) != manifest["sha256"]:
        raise SystemExit(f"Missing or changed archive: {archive}")
    print(f"Verified {archive}")
    files = manifest["files"]
    if args.restore:
        with ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != sorted(files):
                raise SystemExit("Unexpected archive contents")
            args.restore.mkdir(parents=True, exist_ok=False)
            bundle.extractall(args.restore)
        verify(args.restore, files)


if __name__ == "__main__":
    main()
