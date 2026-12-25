import shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptiverag import data
from adaptiverag.engine import build_index

for name in ("nfcorpus", "cranfield"):
    build_index(getattr(data, name)()[0], ROOT / "artifacts/index" / name)
    shutil.copy(ROOT / "artifacts/costs.json", ROOT / "artifacts/index" / name / "costs.json")
    print("built", name)
