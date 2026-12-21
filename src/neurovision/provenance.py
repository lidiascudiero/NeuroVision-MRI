"""Small, portable files shared by the trainer and the workstation."""

import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

PACKAGE = Path(__file__).parent
BANNER = "SYNTHETIC | Software checks only | No clinical or experimental evidence"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_hash():
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        digest.update(path.relative_to(PACKAGE).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", value):
        raise ValueError(f"Invalid ID: {value!r}")
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str),
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src, delimiter="\t" if Path(path).suffix == ".tsv" else ","))


def table(path, data):
    data = list(data)
    if not data:
        raise ValueError(f"Empty table: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=dict.fromkeys(k for row in data for k in row), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def environment():
    import torch

    commit_file = PACKAGE.parents[1] / "REVISION"
    try:
        commit = (
            commit_file.read_text().strip()
            if commit_file.exists()
            else subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=PACKAGE, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit = "uncommitted or unavailable"
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        code_sha256=code_hash(),
        commit=commit,
        python=sys.version,
        platform=platform.platform(),
        cpu=platform.processor(),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        vram_bytes=torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.is_available()
        else 0,
        packages={d.name: d.version for d in distributions() if d.name},
    )


def record(run, event, **info):
    with (run / "events.jsonl").open("a", encoding="utf8") as out:
        out.write(
            json.dumps(
                dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **info), default=str
            )
            + "\n"
        )
