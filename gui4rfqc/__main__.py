"""Allow launching the GUI via ``python -m gui4rfqc``."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
