"""Download pinned data and ONNX models. Nothing is executed from the downloaded packages."""
import hashlib, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NFC = ("https://github.com/keeeevinShen/RAG_nfcorpus", "c50c869746432df8b33a2c2e61a40aa24310afba")
CRAN = ("https://github.com/oussbenk/cranfield-trec-dataset", "1208e6edfb6cb2527b2c44398d3d8fefd3249144")
NPM = "kontexta-reranker-model@1.1.0"

def git_at(url, rev, dest):
    with tempfile.TemporaryDirectory() as t:
        run = lambda *a: subprocess.run(["git", "-C", t, *a], check=True, capture_output=True)
        run("init", "-q"); run("fetch", "-q", "--depth", "1", url, rev); run("checkout", "-q", "FETCH_HEAD")
        dest.mkdir(parents=True, exist_ok=True)
        src = Path(t) / "assets" if (Path(t) / "assets").exists() else Path(t)
        for f in src.iterdir():
            if f.suffix in {".csv", ".xml", ".txt"}:
                shutil.copy(f, dest / f.name)

def main():
    git_at(*NFC, ROOT / "data/nfcorpus")
    git_at(*CRAN, ROOT / "data/cranfield")
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["npm", "pack", "-q", NPM], cwd=t, check=True, capture_output=True)
        with tarfile.open(next(Path(t).glob("*.tgz"))) as tf:
            tf.extractall(t, filter="data")
        shutil.copytree(Path(t) / "package/models/Xenova", ROOT / "models", dirs_exist_ok=True)
    sums = ROOT / "checksums.sha256"
    files = sorted([*ROOT.glob("data/**/*.*"), *ROOT.glob("models/**/*.onnx"), *ROOT.glob("models/**/tokenizer.json")])
    lines = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}\n" for f in files)
    if sums.exists() and "--update" not in sys.argv:
        if sums.read_text() != lines:
            sys.exit("Checksum mismatch: downloaded assets differ from checksums.sha256")
    else:
        sums.write_text(lines)
    print(f"{len(files)} assets verified")

if __name__ == "__main__":
    main()
