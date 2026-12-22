"""Open the local MRI viewer on saved, real study results."""

import argparse
import socket
import threading
import time
import webbrowser
from pathlib import Path

import nibabel as nib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neurovision.config import checked, dataset_path, locate
from neurovision.evaluation.evaluate import cohort
from neurovision.evaluation.regions import MODALITIES, REGIONS
from neurovision.provenance import identifier, read, rows, sha, write
from neurovision.viewer.export import export

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "frontend/dist"


class LocalViewerFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        # Windows can identify .js files as text/plain. Browsers require a
        # JavaScript MIME type for ES modules regardless of the system registry.
        if Path(path).suffix.lower() in {".js", ".mjs"}:
            response.headers["Content-Type"] = "text/javascript; charset=utf-8"
        elif Path(path).suffix.lower() == ".css":
            response.headers["Content-Type"] = "text/css; charset=utf-8"
        response.headers["Cache-Control"] = "no-store"
        return response


def saved_index(folder, run, split):
    path = folder / "index.json"
    if not path.is_file():
        return None
    index = read(path)
    if index.get("run") != run.name or index.get("split") != split:
        return None
    return index


def cached_entry(folder, index, case):
    if index:
        for entry in index["cases"]:
            if entry["id"] == case and all(
                (folder / case / name).is_file() for name in entry["assets"]
            ):
                return entry
    return None


def catalog(run, split, folder, saved):
    """Build the case selector from the evaluated cohort, without exporting volumes."""
    out = run / split
    metrics = {}
    for row in rows(out / "metrics.csv"):
        metrics.setdefault(row["case_id"], {})[row["region"]] = row
    atlas_ok = {
        row["case_id"] for row in rows(out / "atlas_qc.csv") if row["status"] == "ok"
    } if (out / "atlas_qc.csv").is_file() else set()
    entries = []
    dataset = dataset_path(run)
    selected = cohort(run, split)
    for number, row in enumerate(selected, 1):
        if number == 1 or number % 10 == 0 or number == len(selected):
            print(f"Reading case metadata {number}/{len(selected)}", flush=True)
        case = identifier(row["case_id"])
        if case not in metrics:
            raise ValueError(f"Missing evaluation metrics for {case}")
        old = cached_entry(folder, saved, case)
        if old:
            entries.append(old)
            continue
        image = nib.load(dataset / row["image_path"])
        label = nib.load(dataset / row["label_path"])
        points = np.argwhere(np.asanyarray(label.dataobj) > 0)
        center = points.mean(0) if len(points) else (np.array(image.shape[:3]) - 1) / 2
        assets = [f"{name}.nii.gz" for name in MODALITIES]
        for region in REGIONS:
            metric = metrics[case][region]
            counts = {
                "Reference": int(metric["tp"]) + int(metric["fn"]),
                "Prediction": int(metric["tp"]) + int(metric["fp"]),
                "TP": int(metric["tp"]),
                "FP": int(metric["fp"]),
                "FN": int(metric["fn"]),
            }
            for layer, count in counts.items():
                assets.append(f"{region}_{layer}.nii.gz")
                if count:
                    assets.append(f"{region}_{layer}.ply")
        if case in atlas_ok:
            assets.append("atlas.nii.gz")
        entries.append(dict(
            id=case, assets=assets, metrics=metrics[case], affine=image.affine.tolist(),
            center=nib.affines.apply_affine(image.affine, center).tolist(), prediction=True,
        ))
    if not entries:
        raise ValueError("No evaluated cases")
    return dict(
        run=run.name, split=split, cases=entries,
        banner="Research only · Approximate atlas location · Mass effect may distort anatomy",
    )


def create_app(run, split, initial=None):
    if not (BUILD / "index.html").is_file():
        raise FileNotFoundError("Frontend missing. Run npm --prefix frontend ci and "
                                "npm --prefix frontend run build.")
    if checked(run)["synthetic"]:
        raise ValueError("This launcher requires a real study run")
    out = run / split
    complete = read(out / "complete.json")
    if complete["metrics_sha256"] != sha(out / "metrics.csv"):
        raise ValueError("Saved evaluation metrics changed")
    folder = out / "viewer"
    saved = saved_index(folder, run, split)
    print("Preparing the case selector from the saved evaluation…", flush=True)
    index = catalog(run, split, folder, saved)
    cases = {entry["id"]: entry for entry in index["cases"]}
    if initial:
        if initial not in cases:
            raise ValueError("The requested case is not in this evaluated split")
        index["cases"].sort(key=lambda entry: entry["id"] != initial)
    elif saved:
        cached_ids = {entry["id"] for entry in saved["cases"]}
        index["cases"].sort(key=lambda entry: entry["id"] not in cached_ids)
    lock = threading.Lock()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.get("/api/cases")
    def case_index():
        return index

    @app.get("/api/assets/{case}/{asset}")
    def asset_file(case: str, asset: str):
        if case not in cases or asset not in cases[case]["assets"]:
            raise HTTPException(404)
        with lock:
            current = saved_index(folder, run, split)
            entry = cached_entry(folder, current, case)
            if not entry:
                # The shared exporter writes an index for the selected case.
                # Retain previously exported cases when updating that index.
                print("Preparing local case", case, flush=True)
                export(run, split, case)
                fresh = saved_index(folder, run, split)
                if current:
                    merged = {item["id"]: item for item in current["cases"]}
                    merged.update({item["id"]: item for item in fresh["cases"]})
                    fresh["cases"] = list(merged.values())
                    write(folder / "index.json", fresh)
                entry = cached_entry(folder, fresh, case)
            if not entry or asset not in entry["assets"]:
                raise HTTPException(404)
            path = (folder / case / asset).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise HTTPException(404)
        return FileResponse(path, media_type="application/octet-stream",
                            headers={"Cache-Control": "no-store"})

    app.mount("/", LocalViewerFiles(directory=BUILD, html=True))
    return app


def listen(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        if port == 0:
            raise
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    return sock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="final01")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--case", help="Open this case first")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    app = create_app(locate(args.run), args.split, args.case)
    with listen(args.port) as sock:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", log_level="info"))

        def open_when_ready():
            for _ in range(300):
                if server.started:
                    print(f"Viewer: {url}", flush=True)
                    if not args.no_browser and not webbrowser.open(url, new=2):
                        print("Copy the address into your browser.", flush=True)
                    return
                if server.should_exit:
                    return
                time.sleep(0.1)

        print("Starting the local viewer. Keep this window open.", flush=True)
        threading.Thread(target=open_when_ready, daemon=True).start()
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
