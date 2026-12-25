"""Run the deployed server path on test queries: real latency, and agreement with the cached rollout."""
import json, random, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptiverag import data, metrics
from adaptiverag.agents import Env
from adaptiverag.engine import Engine
from adaptiverag.service import Service
from train_eval import load, costs_from

_, queries, splits = data.nfcorpus()
cache = load("nfcorpus_test")
qids = sorted(cache)
env = Env(cache, costs_from(load("nfcorpus_train")))
sample = random.Random(0).sample(range(len(qids)), 60)
svc = Service(Engine(ROOT / "artifacts/index/nfcorpus"), ROOT / "artifacts/policies", tempfile.mktemp())
out = []
for budget in (20, 500, 5000):
    lam, policy, _ = svc._policy_for(budget)
    ends = env.rollout(policy)
    ms, score, same = [], [], 0
    for i in sample:
        s, _, _, t = svc._episode(queries[qids[i]], budget)
        ms.append(t)
        score.append(metrics.ndcg([svc.e.ids[d] for d in s.ranking], splits["test"][qids[i]]))
        same += tuple(s.done) == env.seqs[ends[i]]
    out.append(dict(budget_ms=budget, lam=lam, mean_ms=float(np.mean(ms)), p95_ms=float(np.percentile(ms, 95)),
                    over_budget=int(sum(t > budget for t in ms)), ndcg10=float(np.mean(score)),
                    cached_ndcg10=float(env.ndcg[ends[sample]].mean()), same_path=same, queries=len(sample)))
    print(out[-1])
(ROOT / "artifacts/live.json").write_text(json.dumps(out))
