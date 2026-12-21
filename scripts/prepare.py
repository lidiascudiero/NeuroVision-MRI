"""Thin CLI adapter for neurovision prepare."""

import sys

from neurovision.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "prepare")
    main()
