"""Actions, legality and state features. Offline training and the live server both use this file."""
import time
from collections import Counter
import numpy as np
from .index import tokenize

BM25, RM3, DENSE, FUSE, RERANK, STOP = range(6)
NAMES = ["bm25", "rm3", "dense", "fuse", "rerank", "stop"]
MAX_STEPS, DEPTH, RERANK_K = 4, 100, 20

FEATURES = ["q_len", "q_terms", "idf_max", "idf_mean", "rare_terms", "oov_frac", "has_digit", "is_question",
            "bm25_done", "bm25_top", "bm25_gap", "bm25_decay", "rm3_done", "rm3_overlap",
            "dense_done", "dense_top", "dense_gap", "dense_decay", "both_overlap", "top1_agree",
            "fuse_done", "rerank_done", "cur_lex", "cur_dense", "cur_fused", "steps", "est_spent"]

def rrf(*lists, k=60):
    s = {}
    for l in lists:
        for r, d in enumerate(l):
            s[d] = s.get(d, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda d: (-s[d], d))[:DEPTH]

def overlap(a, b, k=10):
    return len(set(a[:k]) & set(b[:k])) / k

class Session:
    """One query, one episode. `engine` supplies the index, texts and model calls."""
    def __init__(self, engine, query):
        self.e, self.query = engine, query
        self.qw = dict(Counter(tokenize(query)))
        self.done, self.lists, self.scores, self.ranking = [], {}, {}, []
        self.source, self.times, self.expansion, self.ce = None, {}, {}, {}

    def fork(self):
        s = Session.__new__(Session)
        s.__dict__ = {k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in self.__dict__.items()}
        return s

    def legal(self):
        d = set(self.done)
        if RERANK in d:
            return [STOP]
        out = []
        if len(self.done) < MAX_STEPS:
            if BM25 not in d: out.append(BM25)
            if BM25 in d and RM3 not in d: out.append(RM3)
            if DENSE not in d: out.append(DENSE)
            if BM25 in d and DENSE in d and FUSE not in d: out.append(FUSE)
            if self.ranking: out.append(RERANK)
        if self.done:
            out.append(STOP)
        return out

    def step(self, a):
        assert a in self.legal() and a != STOP, f"illegal action {a}"
        t0 = time.perf_counter()
        e = self.e
        if a == BM25:
            ids, s = e.inv.bm25(self.qw, DEPTH)
            self.lists["bm25"], self.scores["bm25"], self.source = ids.tolist(), s, "bm25"
        elif a == RM3:
            self.expansion = e.inv.rm3(self.qw, self.lists["bm25"][:10], self.scores["bm25"][:10])
            ids, s = e.inv.bm25(self.expansion, DEPTH)
            self.lists["rm3"], self.scores["rm3"], self.source = ids.tolist(), s, "rm3"
        elif a == DENSE:
            ids, s = e.dense.search(e.encode(self.query), DEPTH)
            self.lists["dense"], self.scores["dense"], self.source = ids.tolist(), s, "dense"
        elif a == FUSE:
            lex = self.lists.get("rm3", self.lists["bm25"])
            self.lists["fuse"], self.source = rrf(lex, self.lists["dense"]), "fuse"
        ranked = self.lists[self.source]
        if a == RERANK:
            head = self.ranking[:RERANK_K]
            self.ce = dict(zip(head, e.rerank(self.query, head)))
            ranked = sorted(head, key=lambda d: -self.ce[d]) + self.ranking[RERANK_K:]
            self.lists["rerank"] = ranked
        self.ranking = list(ranked)
        self.done.append(a)
        self.times[NAMES[a]] = (time.perf_counter() - t0) * 1000

    def features(self):
        inv = self.e.inv
        idf = [inv.idf[inv.vocab[t]] for t in self.qw if t in inv.vocab] or [0.0]
        words = self.query.split()
        f = dict.fromkeys(FEATURES, 0.0)
        f.update(q_len=np.log1p(len(words)), q_terms=np.log1p(len(self.qw)), idf_max=max(idf) / 8,
                 idf_mean=np.mean(idf) / 8, rare_terms=sum(i > 5 for i in idf) / 3,
                 oov_frac=sum(t not in inv.vocab for t in self.qw) / max(len(self.qw), 1),
                 has_digit=float(any(c.isdigit() for c in self.query)),
                 is_question=float(self.query.lower().startswith(("how", "what", "why", "do", "does", "is", "can", "are"))),
                 steps=len(self.done) / MAX_STEPS, est_spent=sum(self.e.costs.get(NAMES[a], 0) for a in self.done) / 1000)
        for name in ("bm25", "dense"):
            if name in self.lists:
                s = self.scores[name]
                s = np.pad(s[:10], (0, 10 - len(s[:10])))
                top1 = s[0] or 1
                f[f"{name}_done"] = 1
                f[f"{name}_top"] = s[0] / (10 * max(len(self.qw), 1)) if name == "bm25" else s[0]
                f[f"{name}_gap"] = (s[0] - s[1]) / top1
                f[f"{name}_decay"] = s[9] / top1
        if "rm3" in self.lists:
            f["rm3_done"], f["rm3_overlap"] = 1, overlap(self.lists["rm3"], self.lists["bm25"])
        a, b = self.lists.get("bm25"), self.lists.get("dense")
        if a is not None and b is not None:
            f["both_overlap"], f["top1_agree"] = overlap(a, b), float(a[:1] == b[:1])
        f["fuse_done"], f["rerank_done"] = float(FUSE in self.done), float(RERANK in self.done)
        for key, srcs in [("cur_lex", ("bm25", "rm3")), ("cur_dense", ("dense",)), ("cur_fused", ("fuse",))]:
            f[key] = float(self.source in srcs)
        return np.array([f[k] for k in FEATURES], np.float32)
