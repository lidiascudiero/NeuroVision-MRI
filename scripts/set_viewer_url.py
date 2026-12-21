"""Set the public viewer link in the repository README."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- viewer-link:start -->"
END = "<!-- viewer-link:end -->"


def update_viewer_url(readme: Path, url: str) -> None:
    """Replace only the marked link with an HTTPS address."""
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or any(char.isspace() or char in "()<>" for char in url)):
        raise ValueError("Provide a valid HTTPS viewer address")
    content = readme.read_text(encoding="utf-8")
    if content.count(START) != 1 or content.count(END) != 1:
        raise ValueError("README must contain one viewer link block")
    before, remainder = content.split(START, 1)
    _, after = remainder.split(END, 1)
    readme.write_text(
        f"{before}{START}\n[Open the interactive MRI viewer]({url})\n{END}{after}",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public HTTPS address of the deployed viewer")
    args = parser.parse_args()
    try:
        update_viewer_url(ROOT / "README.md", args.url)
    except ValueError as exc:
        parser.error(str(exc))
    print("Updated README.md. Commit and push the change to GitHub.")


if __name__ == "__main__":
    main()
