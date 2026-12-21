import argparse
import os
from datetime import datetime
from pathlib import Path

from .config import checked, locate


def smoke(config, name=None, extended=False):
    from .analysis.report import qc, summarize
    from .data.audit import prepare
    from .data.synthetic import phantom
    from .engine.train import train
    from .evaluation.evaluate import evaluate, freeze
    from .transfer import export_run

    name = name or datetime.now().strftime("smoke-%Y%m%d-%H%M%S-%f")
    from .provenance import identifier

    path = phantom(Path("synthetic") / identifier(name))
    run = prepare(config, path, name)
    qc(run)
    train(run, device="cpu", until=1)
    train(run, device="cpu", resume=True)
    evaluate(run, "val", "cpu")
    freeze(run)
    evaluate(run, "test", "cpu")
    if extended:
        from .analysis import atlas, radiomics
        from .viewer.export import export

        radiomics.analyze(run, "val")
        atlas.analyze(run, "val", None)
        export(run, "val")
    for split in ("val", "test"):
        print(summarize(run, split))
    print(export_run(run, Path("dist")))
    return run


def parser():
    cli = argparse.ArgumentParser(prog="neurovision", description="NeuroVision · MRI research only")
    subs = cli.add_subparsers(dest="action", required=True)
    for key in [
        "smoke",
        "prepare",
        "train",
        "infer",
        "evaluate",
        "freeze",
        "analyze",
        "summarize",
        "serve",
        "restore",
        "export",
        "bundle",
        "qc",
    ]:
        sub = subs.add_parser(key)
        if key not in ("bundle", "restore"):
            sub.add_argument("--run", required=key != "smoke")
        if key in ("smoke", "prepare"):
            sub.add_argument(
                "--config", default="configs/" + ("smoke" if key == "smoke" else "full") + ".yaml"
            )
        if key in ("prepare", "restore"):
            sub.add_argument(
                "--dataset",
                type=Path,
                default=os.getenv("NV_DATASET", "data/raw/Task01_BrainTumour"),
            )
        if key == "prepare":
            sub.add_argument("--published", type=Path)
        if key == "smoke":
            sub.add_argument("--extended", action="store_true")
        if key == "train":
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--until", type=int)
            sub.add_argument("--hours", type=float)
        if key in ("train", "evaluate", "infer"):
            sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if key in ("evaluate", "analyze", "summarize", "serve"):
            sub.add_argument("--split", choices=["val", "test"], default="val")
        if key == "analyze":
            sub.add_argument("--radiomics", action="store_true")
            sub.add_argument("--atlas", action="store_true")
            sub.add_argument("--atlas-dir", type=Path, default=Path("data/atlas"))
        if key == "infer":
            inputs = sub.add_mutually_exclusive_group()
            inputs.add_argument("--case")
            inputs.add_argument("--image", type=Path)
        if key == "serve":
            sub.add_argument("--case")
        if key == "serve":
            sub.add_argument("--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
            sub.add_argument("--port", type=int, default=8000)
        if key == "restore":
            sub.add_argument("--archive", required=True, type=Path)
        if key == "export":
            sub.add_argument("--out", type=Path, default=Path("dist"))
    return cli


def main():
    a = parser().parse_args()
    action = a.action
    if action == "smoke":
        smoke(a.config, a.run, a.extended)
        return
    if action == "prepare":
        from .data.audit import prepare

        print(prepare(a.config, a.dataset, a.run, a.published))
        return
    if action in ("restore", "bundle"):
        from .transfer import bundle, restore

        print(bundle() if action == "bundle" else restore(a.archive, a.dataset))
        return
    run = locate(a.run)
    checked(run)
    if action == "train":
        from .engine.train import train

        train(run, a.resume, a.device, a.until, a.hours)
    if action == "infer":
        from .config import cases
        from .engine.infer import infer

        print(infer(run, a.case or cases(run, "val")[0]["case_id"], a.device, a.image))
    if action == "evaluate":
        from .evaluation.evaluate import evaluate

        print(evaluate(run, a.split, a.device))
    if action == "freeze":
        from .evaluation.evaluate import freeze

        freeze(run)
    if action == "export":
        from .transfer import export_run

        print(export_run(run, a.out))
    if action == "analyze":
        from .analysis import atlas, radiomics

        if not (a.radiomics or a.atlas):
            raise SystemExit("Select --radiomics and/or --atlas")
        if not (run / a.split / "complete.json").exists():
            raise SystemExit("Evaluate this split first")
        if a.atlas:
            atlas.analyze(run, a.split, a.atlas_dir)
        if a.radiomics:
            radiomics.analyze(run, a.split)
    if action in ("qc", "summarize"):
        from .analysis.report import qc, summarize

        print(qc(run) if action == "qc" else summarize(run, a.split))
    if action == "serve":
        import uvicorn

        from .viewer.api import app_for
        from .viewer.export import export

        app = app_for(export(run, a.split, a.case))
        uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
