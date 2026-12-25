"""Train every agent at one lambda (--lam) on train, select on validation, report on test."""
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptiverag import agents, data, metrics
from adaptiverag.index import InvertedIndex
from adaptiverag.pipeline import NAMES

FIXED = {"always_bm25": (0,), "bm25_rm3": (0, 1), "dense": (2,), "hybrid": (0, 2, 3),
         "bm25_rerank": (0, 4), "hybrid_rerank": (0, 2, 3, 4)}
SEEDS = range(5)

def load(name):
    return pickle.loads((ROOT / f"artifacts/cache/{name}.pkl").read_bytes())

def costs_from(train):
    c = {k: float(np.median([q["ms"][k] for q in train.values()])) for k in next(iter(train.values()))["ms"]}
    c["stop"] = 0.0
    return c

def summary(env, ends, lam):
    return dict(ndcg10=float(env.ndcg[ends].mean()), map=float(env.ap[ends].mean()),
                latency_ms=float(env.lat[ends].mean() * 1000), p95_ms=float(np.percentile(env.lat[ends], 95) * 1000),
                reward=float(env.reward(ends, lam).mean()))

def tfidf_baseline():
    docs, queries, splits = data.nfcorpus()
    inv = InvertedIndex.load(ROOT / "artifacts/index/nfcorpus")
    ids = list(docs)
    res = [( [ids[d] for d in inv.tfidf(queries[q])[0]], rel) for q, rel in sorted(splits["test"].items())]
    return dict(ndcg10=float(np.mean([metrics.ndcg(*r) for r in res])),
                map=float(np.mean([metrics.average_precision(*r) for r in res])))

def run(lam):
    raw = load("nfcorpus_train")
    costs = costs_from(raw)
    for ds in ("nfcorpus", "cranfield"):
        (ROOT / f"artifacts/index/{ds}/costs.json").write_text(json.dumps(costs))
    tr, va, te, cr = (agents.Env(c, costs) for c in
                      (raw, load("nfcorpus_val"), load("nfcorpus_test"), load("cranfield_test")))
    learners = {
        "q_learning": lambda s: agents.tabular(tr, va, lam, s),
        "sarsa": lambda s: agents.tabular(tr, va, lam, s, sarsa=True),
        "dqn": lambda s: agents.dqn(tr, va, lam, s),
        "double_dqn": lambda s: agents.dqn(tr, va, lam, s, double=True),
        "ppo": lambda s: agents.ppo(tr, va, lam, s),
    }
    out = dict(lam=lam, costs_ms=costs, n=dict(train=len(tr.roots), val=len(va.roots), test=len(te.roots),
               cranfield=len(cr.roots)), methods={}, transfer={})
    per_query, val_score, policies = {}, {}, {}

    def record(name, ends_by_seed, val_ends_by_seed, env=te, table="methods"):
        rows = [summary(env, e, lam) for e in ends_by_seed]
        out[table][name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[table][name]["reward_std"] = float(np.std([r["reward"] for r in rows]))
        if table == "methods":
            per_query[name] = np.mean([env.reward(e, lam) for e in ends_by_seed], 0)
            val_score[name] = float(np.mean([va.reward(e, lam).mean() for e in val_ends_by_seed]))

    for name, seq in FIXED.items():
        record(name, [te.fixed(seq)], [va.fixed(seq)])
        record(name, [cr.fixed(seq)], None, cr, "transfer")
    router = agents.rule_router(tr, va, lam)
    policies["rule_router"] = [router]
    for name, ucb in (("eps_greedy_bandit", False), ("ucb_bandit", True)):
        arms = [agents.bandit(tr, lam, s, ucb) for s in SEEDS]
        record(name, [te.fixed(a) for a in arms], [va.fixed(a) for a in arms])
    for name, fn in learners.items():
        t = time.time()
        policies[name] = [fn(s) for s in SEEDS]
        print(lam, name, f"{time.time() - t:.0f}s", flush=True)
    for name, ps in policies.items():
        record(name, [te.rollout(p) for p in ps], [va.rollout(p) for p in ps])
        record(name, [cr.rollout(p) for p in ps], None, cr, "transfer")
    for env, table in ((te, "methods"), (cr, "transfer")):
        ends = np.array([max(range(r, nxt), key=lambda i: (env.reward(i, lam), -i)) for r, nxt in
                         zip(env.roots, list(env.roots[1:]) + [len(env.X)])])
        out[table]["oracle"] = summary(env, ends, lam)

    agent = max(learners, key=val_score.get)
    best_fixed = max(FIXED, key=val_score.get)
    out["selected_agent"], out["best_fixed"], out["val_reward"] = agent, best_fixed, val_score
    out["significance"] = {}
    for other in ("rule_router", best_fixed, "always_bm25", "hybrid_rerank"):
        d = per_query[agent] - per_query[other]
        out["significance"][other] = dict(diff=float(d.mean()), ci95=metrics.bootstrap_ci(d),
                                          p=metrics.paired_randomization(per_query[agent], per_query[other]))
    # Deployed policy: best single policy (agent seed or router) on validation.
    cands = [(va.reward(va.rollout(p), lam).mean(), n, i, p) for n, ps in policies.items() for i, p in enumerate(ps)]
    _, name, seed, policy = max(cands, key=lambda c: c[0])
    ends = te.rollout(policy)
    paths = {}
    for e in ends:
        key = " > ".join(NAMES[a] for a in te.seqs[e])
        paths[key] = paths.get(key, 0) + 1
    out["deployed"] = dict(kind=name, seed=seed, test=summary(te, ends, lam),
                           paths=dict(sorted(paths.items(), key=lambda kv: -kv[1])))
    out["router_rule"] = router.rule()
    res = ROOT / "artifacts/results"; res.mkdir(exist_ok=True)
    pol = ROOT / "artifacts/policies"; pol.mkdir(exist_ok=True)
    (res / f"lam_{lam}.json").write_text(json.dumps(out, indent=1))
    d = policy.to_dict()
    d_mean = tr.X.mean(0).tolist()
    (pol / f"lam_{lam}.json").write_text(json.dumps(dict(lam=lam, policy=d, feature_mean=d_mean)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, nargs="+", default=[0, 0.01, 0.02, 0.04, 0.08, 0.16])
    ap.add_argument("--tfidf", action="store_true")
    a = ap.parse_args()
    if a.tfidf:
        (ROOT / "artifacts/tfidf.json").write_text(json.dumps(tfidf_baseline()))
    else:
        for lam in a.lam:
            run(lam)
