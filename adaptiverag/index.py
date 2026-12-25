"""Inverted index (BM25, TF-IDF, RM3) and FAISS dense index, both persisted to disk."""
import json, re
from collections import Counter
from pathlib import Path
import faiss, numpy as np, Stemmer

STOP = set("a an and are as at be but by for from has have how if in into is it its of on or such that the their "
           "then there these they this to was we were what when which who will with can do does".split())
_stem = Stemmer.Stemmer("english")

def tokenize(text):
    return _stem.stemWords([t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP])

def top(scores, k):
    k = min(k, len(scores))
    i = np.argpartition(-scores, k - 1)[:k]
    i = i[np.lexsort((i, -scores[i]))]
    return i[scores[i] > 0], scores[i][scores[i] > 0]

class InvertedIndex:
    k1, b = 0.9, 0.4

    def __init__(self, vocab, ptr, docs, tfs, doclen):
        self.vocab, self.ptr, self.docs, self.tfs, self.doclen = vocab, ptr, docs, tfs, doclen
        self.N = len(doclen)
        df = np.diff(ptr)
        self.idf = np.log(1 + (self.N - df + 0.5) / (df + 0.5))
        self.norm = self.k1 * (1 - self.b + self.b * doclen / doclen.mean())
        fwd = [{} for _ in range(self.N)]
        self.terms = list(vocab)
        for t, term in enumerate(self.terms):
            for d, tf in zip(docs[ptr[t]:ptr[t + 1]], tfs[ptr[t]:ptr[t + 1]]):
                fwd[d][term] = int(tf)
        self.forward = fwd
        w = (1 + np.log(tfs)) * np.repeat(np.log(self.N / df), df)
        self.tfidf_w = w / np.sqrt(np.bincount(docs, w * w, self.N))[docs]

    @classmethod
    def build(cls, texts):
        post, doclen = {}, []
        for d, text in enumerate(texts):
            c = Counter(tokenize(text))
            doclen.append(sum(c.values()))
            for t, tf in c.items():
                post.setdefault(t, []).append((d, tf))
        vocab = {t: i for i, t in enumerate(sorted(post))}
        ptr = np.cumsum([0] + [len(post[t]) for t in vocab])
        flat = np.array([p for t in vocab for p in post[t]])
        return cls(vocab, ptr, flat[:, 0], flat[:, 1], np.array(doclen, float))

    def save(self, path):
        path = Path(path)
        np.savez_compressed(path / "inverted.npz", ptr=self.ptr, docs=self.docs, tfs=self.tfs, doclen=self.doclen)
        (path / "vocab.json").write_text(json.dumps(self.terms))

    @classmethod
    def load(cls, path):
        z = np.load(Path(path) / "inverted.npz")
        vocab = {t: i for i, t in enumerate(json.loads((Path(path) / "vocab.json").read_text()))}
        return cls(vocab, z["ptr"], z["docs"], z["tfs"], z["doclen"])

    def contribution(self, term):
        t = self.vocab[term]
        s = slice(self.ptr[t], self.ptr[t + 1])
        d, tf = self.docs[s], self.tfs[s]
        return d, self.idf[t] * tf * (self.k1 + 1) / (tf + self.norm[d])

    def bm25(self, weights, k=100):
        """weights: {term: query weight}"""
        scores = np.zeros(self.N)
        for term, w in weights.items():
            if term in self.vocab:
                d, c = self.contribution(term)
                scores[d] += w * c
        return top(scores, k)

    def tfidf(self, text, k=100):
        scores = np.zeros(self.N)
        for term, tf in Counter(tokenize(text)).items():
            if term in self.vocab:
                t = self.vocab[term]
                s = slice(self.ptr[t], self.ptr[t + 1])
                scores[self.docs[s]] += (1 + np.log(tf)) * np.log(self.N / (s.stop - s.start)) * self.tfidf_w[s]
        return top(scores, k)

    def rm3(self, query_weights, fb_docs, fb_scores, n_terms=20, alpha=0.5):
        """Relevance model from feedback docs, interpolated with the original query."""
        rm = Counter()
        p = np.asarray(fb_scores) / (np.sum(fb_scores) or 1)
        for d, pd in zip(fb_docs, p):
            for term, tf in self.forward[d].items():
                if len(term) > 2 and not term.isdigit() and self.idf[self.vocab[term]] > 1.0:
                    rm[term] += pd * tf / self.doclen[d]
        best = dict(rm.most_common(n_terms))
        z, qz = sum(best.values()) or 1, sum(query_weights.values()) or 1
        out = {t: alpha * w / qz for t, w in query_weights.items()}
        for t, w in best.items():
            out[t] = out.get(t, 0) + (1 - alpha) * w / z
        return out

class DenseIndex:
    def __init__(self, index):
        self.index = index

    @classmethod
    def build(cls, vectors):
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors.astype("float32"))
        return cls(index)

    def save(self, path):
        faiss.write_index(self.index, str(Path(path) / "dense.faiss"))

    @classmethod
    def load(cls, path):
        return cls(faiss.read_index(str(Path(path) / "dense.faiss")))

    def search(self, qvec, k=100):
        s, i = self.index.search(qvec[None].astype("float32"), min(k, self.index.ntotal))
        return i[0], s[0].astype(float)
