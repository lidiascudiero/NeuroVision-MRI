"""Thin CLI adapter for neurovision summarize."""

import sys

from neurovision.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "summarize")
    main()
