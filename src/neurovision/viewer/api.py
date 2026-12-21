import mimetypes

from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..provenance import PACKAGE, read


def app_for(folder):
    # Windows registry associations can otherwise serve ES modules as text/plain.
    for extension in (".js", ".mjs"):
        mimetypes.add_type("text/javascript", extension)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    manifest = read(folder / "index.json")
    allowed = {r["id"]: set(r["assets"]) for r in manifest["cases"]}

    @app.get("/api/cases")
    def index():
        return manifest

    @app.get("/api/assets/{case}/{asset}")
    def fetch(case: str, asset: str):
        path = (folder / case / asset).resolve()
        if (
            asset not in allowed.get(case, set())
            or not path.is_relative_to(folder.resolve())
            or not path.is_file()
        ):
            raise HTTPException(404)
        return FileResponse(
            path, media_type="application/octet-stream", headers={"Cache-Control": "no-store"}
        )

    dist = PACKAGE.parents[1] / "frontend/dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
