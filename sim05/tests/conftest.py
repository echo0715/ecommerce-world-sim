"""pytest set-up: make `import sim05` and `import sim_v04` work when running `python3 -m pytest -q sim05/tests` from
checks/ (or from anywhere)."""
import os
import sys

CHECKS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if CHECKS not in sys.path:
    sys.path.insert(0, CHECKS)
