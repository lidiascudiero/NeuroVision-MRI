"""Run local analysis notebooks in fresh kernels and retain private executed copies."""

import argparse
import asyncio
import os
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from traitlets.config import Config

from scripts import review


def execute(start=4, end=11):
    run, split, _ = review.session()
    if split == "test":
        start = max(start, 6)
    if not 4 <= start <= end <= 11:
        raise ValueError("Select stages 04 through 11. Test review starts at 06.")
    dest = run / split / "notebooks"
    dest.mkdir(parents=True, exist_ok=True)
    for stage in range(start, end + 1):
        (template,) = (review.ROOT / "notebooks").glob(f"{stage:02d}_*.ipynb")
        print("Executing", template.name, flush=True)
        book = nbformat.read(template, as_version=4)
        nbformat.validate(book)
        settings = Config()
        settings.KernelManager.transport_encryption = "auto"
        client = NotebookClient(
            book, kernel_name="python3", timeout=None, allow_errors=False, config=settings
        )
        client.execute(cwd=str(review.ROOT))
        target = dest / template.name
        temp = target.with_suffix(".tmp")
        temp.write_text(nbformat.writes(book), encoding="utf-8")
        temp.replace(target)
        print("Saved", target, flush=True)
    if end == 11:
        print("Offline report", dest.parent / "review.html")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="final01")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--start", type=int, default=4)
    parser.add_argument("--end", type=int, default=11)
    parser.add_argument("--case", help="Use a case ID from the selected cohort")
    args = parser.parse_args()
    os.environ.update(NV_RUN_ID=args.run, NV_SPLIT=args.split)
    if args.case:
        os.environ["NV_CASE"] = args.case
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with tempfile.TemporaryDirectory() as runtime:
        os.environ["JUPYTER_RUNTIME_DIR"] = runtime
        os.environ["IPYTHONDIR"] = os.path.join(runtime, "ipython")
        execute(args.start, args.end)


if __name__ == "__main__":
    main()
