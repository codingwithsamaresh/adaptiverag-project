"""Serialisable policies with one interface: scores(x, done) -> preference for each of the 6 actions."""
import numpy as np
from .pipeline import FEATURES, BM25, STOP

def forward(params, X):
    acts = [X]
    for i, (W, b) in enumerate(params):
        X = X @ W + b
        if i < len(params) - 1:
            X = np.maximum(X, 0)
        acts.append(X)
    return X, acts

class MLPPolicy:
    def __init__(self, params, mean, std, kind):
        self.params = [(np.asarray(W), np.asarray(b)) for W, b in params]
        self.mean, self.std, self.kind = np.asarray(mean), np.asarray(std), kind

    def scores(self, x, done):
        return forward(self.params, (x - self.mean) / self.std)[0]

    def to_dict(self):
        return dict(type="mlp", kind=self.kind, mean=self.mean.tolist(), std=self.std.tolist(),
                    params=[(W.tolist(), b.tolist()) for W, b in self.params])

BINS = ("bm25_gap", "both_overlap", "idf_mean")

def table_key(x, done, medians):
    bits = "".join(str(int(x[FEATURES.index(f)] > medians[f])) for f in BINS)
    return ",".join(map(str, done)) + "|" + bits

class TablePolicy:
    kind = "table"

    def __init__(self, q, medians, kind="q_learning"):
        self.q, self.medians, self.kind = q, medians, kind

    def scores(self, x, done):
        return np.asarray(self.q.get(table_key(x, done, self.medians), [0.0] * 6))

    def to_dict(self):
        return dict(type="table", kind=self.kind, medians=self.medians, q={k: list(map(float, v)) for k, v in self.q.items()})

class RouterPolicy:
    """Run `prefix`, test one feature, then follow pipeline `low` or `high`."""
    kind = "rule_router"

    def __init__(self, prefix, feature, threshold, low, high):
        self.prefix, self.feature, self.threshold = list(prefix), feature, float(threshold)
        self.low, self.high = list(low), list(high)

    def scores(self, x, done):
        done = list(done)
        if len(done) < len(self.prefix):
            plan = self.prefix
        elif len(done) == len(self.prefix):
            plan = self.high if x[FEATURES.index(self.feature)] > self.threshold else self.low
        else:
            plan = self.low if done == self.low[:len(done)] else self.high
        out = np.zeros(6)
        out[plan[len(done)] if len(done) < len(plan) else STOP] = 1
        return out

    def rule(self):
        return (f"after {self.prefix}: if {self.feature} > {self.threshold:.4f} run {self.high}, "
                f"else run {self.low} (action ids)")

    def to_dict(self):
        return dict(type="router", prefix=self.prefix, feature=self.feature, threshold=self.threshold,
                    low=self.low, high=self.high)

def from_dict(d):
    d = dict(d)
    t = d.pop("type")
    return {"mlp": MLPPolicy, "table": TablePolicy, "router": RouterPolicy}[t](**d)

def choose(policy, x, done, legal):
    s = policy.scores(x, done)
    return max(legal, key=lambda a: s[a])
