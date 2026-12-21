import ast
from pathlib import Path

import nbformat
import pytest

from neurovision.provenance import sha, write
from scripts import review


def test_analysis_notebooks():
    for stage in range(4, 12):
        (path,) = Path("notebooks").glob(f"{stage:02d}_*.ipynb")
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                assert cell.outputs == []
                ast.parse(cell.source)


def test_analysis_requires_frozen_completed_test(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "locate", lambda name: tmp_path)
    monkeypatch.setattr(review, "checked", lambda run: {"synthetic": True})
    monkeypatch.setattr(review, "title", lambda run: "SYNTHETIC")
    monkeypatch.setattr(review, "protocol", lambda run: {"version": 1})
    monkeypatch.setenv("NV_RUN_ID", "fixture")
    monkeypatch.setenv("NV_SPLIT", "test")
    monkeypatch.setenv("NV_RUNS", str(tmp_path))
    with pytest.raises(ValueError, match="closed"):
        review.session()
    write(tmp_path / "freeze.json", {"version": 1})
    with pytest.raises(ValueError, match="No completed"):
        review.session()
    metrics = tmp_path / "test/metrics.csv"
    best = tmp_path / "checkpoints/best.pt"
    for path in (metrics, best):
        path.parent.mkdir()
        path.write_text("fixture")
    write(metrics.parent / "complete.json", {"best": sha(best), "metrics_sha256": sha(metrics)})
    assert review.session()[1] == "test"
    metrics.write_text("changed")
    with pytest.raises(ValueError, match="metrics changed"):
        review.session()
    assert review.session(validation_only=True)[1] == "val"


def test_html_cells_escape_external_text():
    html = review.grid([dict(reason="<script>")], ["reason"])
    assert "&lt;script&gt;" in html and "<script>" not in html
