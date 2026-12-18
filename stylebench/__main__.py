"""Run stylebench as `python -m stylebench` or `python stylebench`."""

import sys
from pathlib import Path

_pkg_dir = Path(__file__).resolve().parent

# Direct invocation (`python stylebench` / `python stylebench/__main__.py`)
# puts the package directory itself on sys.path, where it could shadow stdlib
# modules with same-named files and cannot see the parent package. Drop it and
# put the parent directory first instead; `-m stylebench` is unaffected.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _pkg_dir]
sys.path.insert(0, str(_pkg_dir.parent))

from stylebench.cli import main

if __name__ == "__main__":
    main()
