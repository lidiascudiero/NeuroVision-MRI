"""Thin CLI adapter for neurovision evaluate."""

import sys

from neurovision.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "evaluate")
    main()
