"""Extract only Task01 metadata and labelled NIfTI pairs into a new directory."""

import argparse
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from neurovision.provenance import identifier, sha, write


def extract(source, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source) as archive:
        chosen = []
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] != "Task01_BrainTumour" or not member.isfile():
                continue
            if parts[-1].startswith("."):
                continue
            if (
                len(parts) == 3
                and parts[1] in ("imagesTr", "labelsTr")
                and parts[2].endswith(".nii.gz")
            ):
                identifier(parts[2][:-7])
            elif parts[1:] != ("dataset.json",):
                continue
            chosen.append(member)
        if not chosen or sum(m.size for m in chosen) > shutil.disk_usage(target.parent).free:
            raise ValueError("No matching input or insufficient free space")
        target.mkdir()
        for member in chosen:
            dest = target.joinpath(*PurePosixPath(member.name).parts[1:])
            dest.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    write(
        target / "archive.json",
        dict(filename=source.name, sha256=sha(source), file_count=len(chosen)),
    )
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("target", type=Path, nargs="?", default=Path("data/raw/Task01_BrainTumour"))
    args = cli.parse_args()
    print(extract(args.archive, args.target))
