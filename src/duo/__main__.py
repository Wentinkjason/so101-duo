"""python -m duo ... is the same as duo ..."""
import sys

from duo.cli import main

if __name__ == "__main__":
    sys.exit(main())
