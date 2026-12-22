import sys
from pathlib import Path

for p in (Path(__file__).parent, Path(__file__).parent.parent):  # shared helpers, and gym_harness from any folder
    sys.path.insert(0, str(p))
