"""Build indexes, then run every legal action sequence for every query and cache the outcomes.
Resumable: rerun until it prints DONE. Cross-encoder scores are computed once per (query, doc)."""
import argparse, pickle, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptiverag import data, metrics
from adaptiverag.engine import Engine, build_index
from adaptiverag.pipeline import Session, STOP, NAMES

class CachedEngine(Engine):
    """Memoises model outputs per query and records their true compute time."""
    def begin(self):
        self.cache, self.qvec, self.pair_ms, self.enc_ms = {}, None, [], 0

    def encode(self, text):
        if self.qvec is None:
            t = time.perf_counter(); self.qvec = super().encode(text); self.enc_ms = (time.perf_counter() - t) * 1000
        return self.qvec

    def rerank(self, query, docs):
        new = [d for d in docs if d not in self.cache]
        if new:
            t = time.perf_counter(); self.cache.update(zip(new, super().rerank(query, new)))
            self.pair_ms.append((time.perf_counter() - t) * 1000 / len(new))
        return np.array([self.cache[d] for d in docs])

def run_query(engine, query, rels):
    engine.begin()
    nodes, times = {}, {}
    def visit(s):
        ranked = [engine.ids[d] for d in s.ranking]
        acts = s.legal()
        nodes[tuple(s.done)] = dict(x=s.features(), legal=acts, ndcg=metrics.ndcg(ranked, rels),
                                    ap=metrics.average_precision(ranked, rels))
        for a in acts:
            if a != STOP:
                c = s.fork(); c.step(a)
                times.setdefault(NAMES[a], []).append(c.times[NAMES[a]])
                visit(c)
    visit(Session(engine, query))
    ms = {k: float(np.median(v)) for k, v in times.items()}
    ms["dense"] = ms["dense"] + engine.enc_ms
    ms["rerank"] = float(np.median(engine.pair_ms)) * 20 if engine.pair_ms else 0.0
    return dict(nodes=nodes, ms=ms)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--seconds", type=int, default=0, help="stop early after this long")
    args = ap.parse_args()
    start = time.time()
    out = data.ROOT / "artifacts/cache"
    out.mkdir(parents=True, exist_ok=True)
    for ds in ("nfcorpus", "cranfield"):
        docs, queries, splits = getattr(data, ds)()
        idx = data.ROOT / "artifacts/index" / ds
        if not (idx / "dense.faiss").exists():
            build_index(docs, idx)
        engine = CachedEngine(idx)
        for split, qrels in splits.items():
            qids = sorted(qrels)
            if split == "train":
                qids = sorted(random.Random(0).sample(qids, min(args.train, len(qids))))
            path = out / f"{ds}_{split}.pkl"
            done = pickle.loads(path.read_bytes()) if path.exists() else {}
            for n, q in enumerate(qids):
                if q in done:
                    continue
                if args.seconds and time.time() - start > args.seconds:
                    path.write_bytes(pickle.dumps(done)); sys.exit(f"paused {ds}/{split} {len(done)}/{len(qids)}")
                done[q] = run_query(engine, queries[q], qrels[q])
            path.write_bytes(pickle.dumps(done))
            print(ds, split, len(done))
    print("DONE")
