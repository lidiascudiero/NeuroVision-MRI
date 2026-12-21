"""Self-contained training records without any input MRI or local dataset binding."""

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from .config import bind, checked, root_for
from .provenance import PACKAGE, environment, identifier, sha


def bundle(out=Path("dist/neurovision-source.zip")):
    root = PACKAGE.parents[1]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [
            root / "pyproject.toml",
            *sorted((root / "configs").glob("*.yaml")),
            *sorted(PACKAGE.rglob("*.py")),
        ]:
            z.write(path, path.relative_to(root).as_posix())
        z.writestr("REVISION", environment()["commit"])
    return out


def export_run(run, destination):
    cfg = checked(run)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tag = "synthetic" if cfg["synthetic"] else "real"
    path = destination / f"{run.name}-{tag}.zip"
    checksums = {}
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for asset in sorted(run.rglob("*")):
            if (
                "viewer" in asset.relative_to(run).parts
                or not asset.is_file()
                or asset.name == "dataset.local.json"
                or asset.suffix == ".tmp"
            ):
                continue
            if asset.is_symlink() or not asset.resolve().is_relative_to(run.resolve()):
                raise ValueError("Unexpected linked file")
            rel = asset.relative_to(run).as_posix()
            checksums[rel] = sha(asset)
            z.write(asset, rel)
        z.writestr(
            "BUNDLE.json",
            json.dumps(dict(run=run.name, synthetic=cfg["synthetic"], files=checksums)),
        )
    tmp.replace(path)
    path.with_suffix(".zip.sha256").write_text(sha(path) + "  " + path.name + "\n")
    return path


def restore(archive, dataset):
    archive = Path(archive)
    sidecar = archive.with_suffix(".zip.sha256")
    if sidecar.exists() and sha(archive) != sidecar.read_text().split()[0]:
        raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read("BUNDLE.json"))
        root = root_for(info)
        root.mkdir(parents=True, exist_ok=True)
        run = root / identifier(info["run"])
        if run.exists():
            raise FileExistsError(run)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            for name, digest in info["files"].items():
                if "\\" in name or ":" in name or ".." in name.split("/") or name.startswith("/"):
                    raise ValueError("Unsafe path in bundle")
                target = stage / name
                if not target.resolve().is_relative_to(stage.resolve()):
                    raise ValueError("Unsafe archive")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if sha(target) != digest:
                    raise ValueError("Artifact checksum mismatch: " + name)
            cfg = checked(stage)
            if info["synthetic"] != cfg["synthetic"]:
                raise ValueError("Wrong provenance")
            bind(stage, dataset)
            stage.rename(run)
    return run
