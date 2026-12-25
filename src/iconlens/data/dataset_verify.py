"""Verify or extract an IconLens dataset archive. Standard library only."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree_digest(lines):
    """Digest of sorted "<sha256>  <name>\n" lines. Names are archive paths."""
    total = hashlib.sha256()
    for name, value in sorted(lines):
        total.update(f"{value}  {name}\n".encode())
    return total.hexdigest()


def check(manifest, names, read):
    present = set(names)
    for name, expected in manifest["files"].items():
        if name not in present:
            raise SystemExit(f"Missing file: {name}")
        if digest(read(name)) != expected:
            raise SystemExit(f"Changed file: {name}")
    for root, expected in manifest["trees"].items():
        lines = []
        size = 0
        for name in names:
            if name.startswith(root + "/"):
                data = read(name)
                lines.append((name, digest(data)))
                size += len(data)
        if len(lines) != expected["files"] or size != expected["bytes"]:
            raise SystemExit(
                f"Unexpected contents in {root}: {len(lines)} files, {size} bytes"
            )
        if tree_digest(lines) != expected["sha256"]:
            raise SystemExit(f"Changed files in {root}")
    print(f"Verified {len(manifest['files'])} files and {len(manifest['trees'])} trees")


def verify_archive(path):
    with ZipFile(path) as bundle:
        # The packager emits only relative POSIX file paths, never directory entries.
        names = bundle.namelist()
        if len(set(names)) != len(names):
            raise SystemExit("Duplicate archive entry")
        for name in names:
            if (
                "\\" in name
                or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise SystemExit(f"Invalid archive path: {name}")
        manifest = json.loads(bundle.read("manifest.json"))
        names.remove("manifest.json")
        roots = tuple(root + "/" for root in manifest["trees"])
        for name in names:
            if name not in manifest["files"] and not name.startswith(roots):
                raise SystemExit(f"Unexpected archive entry: {name}")
        check(manifest, names, bundle.read)
    print(f"Verified {path}")
    return manifest


def verify_folder(folder):
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    names = [
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    ]
    names.remove("manifest.json")
    roots = tuple(root + "/" for root in manifest["trees"])
    for name in names:
        if name not in manifest["files"] and not name.startswith(roots):
            raise SystemExit(f"Unexpected file: {name}")
    check(manifest, names, lambda name: (folder / name).read_bytes())
    print(f"Verified {folder}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=HERE, help="Extracted bundle"
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--extract", type=Path, help="Extract into a new directory")
    args = parser.parse_args()
    if args.extract and not args.archive:
        parser.error("--extract needs --archive")
    if args.archive:
        verify_archive(args.archive)
        if args.extract:
            with ZipFile(args.archive) as bundle:
                args.extract.mkdir(parents=True, exist_ok=False)
                bundle.extractall(args.extract)
            verify_folder(args.extract)
    else:
        verify_folder(args.folder)


if __name__ == "__main__":
    main()
