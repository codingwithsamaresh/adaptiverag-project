import csv, re, sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parents[1]

def _rows(p):
    with open(p, encoding="utf-8") as f:
        yield from csv.DictReader(f)

def nfcorpus():
    d = ROOT / "data/nfcorpus"
    docs = {r["_id"]: (r["title"] + ". " + r["text"]).strip() for r in _rows(d / "corpus.csv")}
    queries = {r["_id"]: r["text"] for r in _rows(d / "queries.csv")}
    splits = {}
    for name, fn in [("train", "train"), ("val", "validation"), ("test", "test")]:
        q = {}
        for r in _rows(d / f"{fn}.csv"):
            q.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
        splits[name] = q
    return docs, queries, splits

def cranfield():
    """Qrel topic ids are 1..225 by POSITION, not the <num> printed in the query file."""
    d = ROOT / "data/cranfield"
    tag = lambda s, t: (re.search(f"<{t}>(.*?)</{t}>", s, re.S) or [None, ""])[1].strip()
    raw = (d / "cran.all.1400.xml").read_text()
    docs = {tag(b, "docno"): " ".join(tag(b, "text").split()) for b in re.findall(r"<doc>(.*?)</doc>", raw, re.S)}
    tops = re.findall(r"<top>(.*?)</top>", (d / "cran.qry.xml").read_text(), re.S)
    queries = {str(i + 1): " ".join(tag(b, "title").split()) for i, b in enumerate(tops)}
    qrels = {}
    for line in (d / "cranqrel.trec.txt").read_text().split("\n"):
        if line.strip():
            q, _, doc, rel = line.split()
            if int(rel) > 0:
                qrels.setdefault(q, {})[doc] = int(rel)
    return docs, queries, {"test": qrels}
