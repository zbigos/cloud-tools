import sys
from pathlib import Path

# src-layout package, runnable without installing: PYTHONPATH-free test runs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
