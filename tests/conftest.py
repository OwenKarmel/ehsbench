from pathlib import Path
import sys

REPO = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(REPO))
