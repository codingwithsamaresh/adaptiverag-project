import numpy as np

def ndcg(ranked, rels, k=10):
    """Linear gain, as in trec_eval."""
    disc = 1 / np.log2(np.arange(2, k + 2))
    gains = np.array([rels.get(d, 0) for d in ranked[:k]], float)
    ideal = np.array(sorted(rels.values(), reverse=True)[:k], float)
    z = (ideal * disc[: len(ideal)]).sum()
    return float((gains * disc[: len(gains)]).sum() / z) if z else 0.0

def average_precision(ranked, rels):
    n_rel = sum(v > 0 for v in rels.values())
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if rels.get(d, 0) > 0:
            hits += 1
            total += hits / i
    return total / n_rel if n_rel else 0.0

def paired_randomization(a, b, n=20000, seed=0):
    """Two-sided p-value for mean(a - b) == 0 on paired per-query scores."""
    d = np.asarray(a) - np.asarray(b)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], (n, len(d)))
    return float((1 + (np.abs(signs @ d / len(d)) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))

def bootstrap_ci(d, n=5000, seed=0):
    d = np.asarray(d)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])]
