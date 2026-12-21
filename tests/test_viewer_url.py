import pytest

from scripts.set_viewer_url import update_viewer_url


def test_update_viewer_url_preserves_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Study\n<!-- viewer-link:start -->\nold\n<!-- viewer-link:end -->\nDetails\n",
        encoding="utf-8",
    )
    update_viewer_url(readme, "https://example.pages.dev/")
    content = readme.read_text(encoding="utf-8")
    assert content.startswith("# Study\n<!-- viewer-link:start -->")
    assert "[Open the interactive MRI viewer](https://example.pages.dev/)" in content
    assert content.endswith("<!-- viewer-link:end -->\nDetails\n")


@pytest.mark.parametrize("url", ["http://example.org", "https://", "https://x.test/a)b"])
def test_update_viewer_url_rejects_invalid_addresses(tmp_path, url):
    readme = tmp_path / "README.md"
    readme.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError):
        update_viewer_url(readme, url)
    assert readme.read_text(encoding="utf-8") == "unchanged"
