"""Archive unselected visible PNGs without altering selected masks."""
from __future__ import annotations

import argparse
import errno
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


def check_archive(path, expected):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(expected) or set(z.namelist()) != expected:
            raise ValueError(f"Wrong members in {path}")
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"Bad CRC in {path}: {bad}")


def compact(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    total = 0
    for video, data in manifest["videos"].items():
        directory = output / data["annotation_directory"]
        selected = {f"{f}.png" for f in data["selected_frame_ids"]}
        expected = {f"{f['frame_id']}.png" for f in data["frames"]} - selected
        if not all((directory / f).is_file() for f in selected):
            raise FileNotFoundError(f"Missing selected PNGs for {video}")
        dest = directory / "unselected.zip"
        existing = {f.name for f in directory.glob("*.png")} - selected
        if not expected:
            continue
        if dest.exists():
            check_archive(dest, expected)
            with zipfile.ZipFile(dest) as z:
                for f in existing:
                    if z.read(f) != (directory / f).read_bytes():
                        raise ValueError(f"Archive differs from loose file {video}/{f}")
        else:
            if existing != expected:
                raise ValueError(f"Missing or extra source PNGs for {video}")
            tempdir = Path(tempfile.mkdtemp(prefix=f"sailvos-mask-{video}-"))
            temp = tempdir / "unselected.zip"
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for f in sorted(expected):
                    z.write(directory / f, f)
            check_archive(temp, expected)
            # Free one inode if necessary; the complete, CRC-verified temporary
            # archive remains on disk until the durable destination is verified.
            print(f"Verified temporary archive {temp}", flush=True)
            try:
                shutil.copyfile(temp, dest)
            except OSError as e:
                if e.errno not in (errno.EDQUOT, errno.ENOSPC):
                    raise
                if dest.exists():
                    dest.unlink()
                first = min(existing)
                (directory / first).unlink()
                existing.remove(first)
                try:
                    shutil.copyfile(temp, dest)
                except OSError as e2:
                    if e2.errno not in (errno.EDQUOT, errno.ENOSPC):
                        raise
                    if dest.exists():
                        dest.unlink()
                    # If the quota is byte-based as well, release the remaining
                    # redundant PNGs, but never discard the verified temp archive.
                    for f in sorted(existing):
                        (directory / f).unlink()
                    existing.clear()
                    shutil.copyfile(temp, dest)
            check_archive(dest, expected)
            shutil.rmtree(tempdir)
        for f in sorted(existing):
            (directory / f).unlink()
        total += len(expected)
        print(f"{video}: archived {len(expected):,} masks, kept {len(selected)} selected PNGs", flush=True)
    print(f"Archived {total:,} non-selected PNG masks", flush=True)


def unpack(output):
    """Restore all loose PNGs, removing each archive only after verification."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    for video, data in manifest["videos"].items():
        directory = output / data["annotation_directory"]
        packed = directory / "unselected.zip"
        if not packed.is_file():
            continue
        expected = {f"{f['frame_id']}.png" for f in data["frames"]} - {
            f"{f}.png" for f in data["selected_frame_ids"]}
        check_archive(packed, expected)
        with zipfile.ZipFile(packed) as z:
            for f in sorted(expected):
                destination = directory / f
                payload = z.read(f)
                if destination.exists():
                    if destination.read_bytes() != payload:
                        raise ValueError(f"Existing PNG differs from archive: {destination}")
                    continue
                partial = destination.with_suffix(".png.partial")
                partial.write_bytes(payload)
                partial.replace(destination)
        packed.unlink()
        print(f"{video}: restored {len(expected):,} masks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unpack", action="store_true", help="Restore the full loose-PNG layout")
    args = parser.parse_args()
    (unpack if args.unpack else compact)(args.output)
