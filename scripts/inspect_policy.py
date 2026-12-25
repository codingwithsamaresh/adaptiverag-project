"""Which features drive each deployed policy? Share of decisions that change when a feature is shuffled."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptiverag.agents import Env
from adaptiverag.pipeline import FEATURES
from adaptiverag.policy import from_dict, choose
from train_eval import load, costs_from

env = Env(load("nfcorpus_test"), costs_from(load("nfcorpus_train")))
nodes = np.flatnonzero(~env.terminal)
rng = np.random.default_rng(0)
out = {}
for p in sorted((ROOT / "artifacts/policies").glob("*.json")):
    pol = from_dict(json.loads(p.read_text())["policy"])
    act = lambda X: np.array([choose(pol, x, env.seqs[n], np.flatnonzero(env.mask[n])) for x, n in zip(X, nodes)])
    base, change = act(env.X[nodes]), {}
    for i, f in enumerate(FEATURES):
        X = env.X[nodes].copy(); X[:, i] = rng.permutation(X[:, i])
        change[f] = float((act(X) != base).mean())
    out[p.stem] = sorted(change.items(), key=lambda kv: -kv[1])[:5]
    print(p.stem, out[p.stem])
(ROOT / "artifacts/inspection.json").write_text(json.dumps(out))
