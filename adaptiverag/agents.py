"""Cached-episode environment and the learning agents (bandits, tabular, DQN, Double DQN, PPO)."""
import numpy as np
from .pipeline import FEATURES, NAMES, STOP
from .policy import MLPPolicy, TablePolicy, RouterPolicy, forward, table_key, BINS

class Env:
    """Flattens per-query action trees into arrays. A node is a sequence of actions already taken."""
    def __init__(self, cache, costs):
        X, child, ndcg, ap, lat, seqs, roots = [], [], [], [], [], [], []
        spent = FEATURES.index("est_spent")
        for q in sorted(cache):
            nodes = cache[q]["nodes"]
            ids = {s: len(X) + i for i, s in enumerate(nodes)}
            roots.append(ids[()])
            for s, n in nodes.items():
                secs = sum(costs[NAMES[a]] for a in s) / 1000
                x = n["x"].copy(); x[spent] = secs
                X.append(x); ndcg.append(n["ndcg"]); ap.append(n["ap"]); lat.append(secs); seqs.append(s)
                child.append([ids[s + (a,)] if a != STOP and a in n["legal"] else (ids[s] if a in n["legal"] else -1)
                              for a in range(6)])
        self.X, self.child = np.array(X), np.array(child)
        self.mask = self.child >= 0
        self.ndcg, self.ap, self.lat = np.array(ndcg), np.array(ap), np.array(lat)
        self.seqs, self.roots = seqs, np.array(roots)
        self.terminal = self.mask.sum(1) == self.mask[:, STOP]   # only STOP left

    def step(self, nodes, actions, lam):
        nxt = self.child[nodes, actions]
        r = self.ndcg[nxt] - self.ndcg[nodes] - lam * (self.lat[nxt] - self.lat[nodes])
        return nxt, r, (actions == STOP) | self.terminal[nxt]

    def rollout(self, policy):
        out = []
        for n in self.roots:
            while not self.terminal[n]:
                s = policy.scores(self.X[n], self.seqs[n])
                a = max(np.flatnonzero(self.mask[n]), key=lambda a: s[a])
                if a == STOP:
                    break
                n = self.child[n, a]
            out.append(n)
        return np.array(out)

    def fixed(self, seq):
        out = []
        for n in self.roots:
            for a in seq:
                if self.child[n, a] >= 0:      # e.g. nothing to re-rank when BM25 matched nothing
                    n = self.child[n, a]
            out.append(n)
        return np.array(out)

    def reward(self, ends, lam):
        return self.ndcg[ends] - lam * self.lat[ends]

def pipelines(env):
    return sorted({s for s in env.seqs if s}, key=lambda s: (len(s), s))

class MLP:
    def __init__(self, sizes, rng, lr, out_scale=0.1):
        self.p = [[rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)] for i, o in zip(sizes, sizes[1:])]
        self.p[-1][0] *= out_scale
        self.m = [[0, 0] for _ in self.p]; self.v = [[0, 0] for _ in self.p]
        self.t, self.lr = 0, lr

    def __call__(self, X):
        return forward(self.p, X)

    def update(self, acts, grad_out):
        grads = [None] * len(self.p)
        g = grad_out
        for i in range(len(self.p) - 1, -1, -1):
            grads[i] = [acts[i].T @ g, g.sum(0)]
            if i:
                g = (g @ self.p[i][0].T) * (acts[i] > 0)
        self.t += 1
        for i, layer in enumerate(grads):
            for j, d in enumerate(layer):
                self.m[i][j] = 0.9 * self.m[i][j] + 0.1 * d
                self.v[i][j] = 0.999 * self.v[i][j] + 0.001 * d * d
                mh, vh = self.m[i][j] / (1 - 0.9 ** self.t), self.v[i][j] / (1 - 0.999 ** self.t)
                self.p[i][j] = self.p[i][j] - self.lr * mh / (np.sqrt(vh) + 1e-8)

    def copy_params(self):
        return [(W.copy(), b.copy()) for W, b in self.p]

def _norm(env):
    return env.X.mean(0), env.X.std(0) + 1e-6

class _Best:
    """Keeps the checkpoint with the highest validation reward."""
    def __init__(self, val, lam):
        self.val, self.lam, self.score, self.policy = val, lam, -1e9, None

    def offer(self, policy):
        s = self.val.reward(self.val.rollout(policy), self.lam).mean()
        if s > self.score:
            self.score, self.policy = s, policy

def dqn(train, val, lam, seed=0, double=False, iters=4000, width=64):
    rng = np.random.default_rng(seed)
    mean, std = _norm(train)
    Z = (train.X - mean) / std
    net = MLP([Z.shape[1], width, width, 6], rng, 1e-3)
    target = net.copy_params()
    cap, size, ptr, envs = 50000, 0, 0, 32
    buf = [np.zeros(cap, int), np.zeros(cap, int), np.zeros(cap), np.zeros(cap, int), np.zeros(cap, bool)]
    cur = rng.choice(train.roots, envs)
    best = _Best(val, lam)
    for it in range(1, iters + 1):
        eps = max(0.05, 1 - it / (0.5 * iters))
        greedy = np.where(train.mask[cur], net(Z[cur])[0], -1e9).argmax(1)
        rand = (rng.random((envs, 6)) * train.mask[cur]).argmax(1)
        a = np.where(rng.random(envs) < eps, rand, greedy)
        nxt, r, done = train.step(cur, a, lam)
        idx = (ptr + np.arange(envs)) % cap
        for arr, val_ in zip(buf, (cur, a, r, nxt, done)):
            arr[idx] = val_
        ptr, size = (ptr + envs) % cap, min(size + envs, cap)
        cur = np.where(done, rng.choice(train.roots, envs), nxt)
        j = rng.integers(0, size, 128)
        s, act, rew, s2, d = (arr[j] for arr in buf)
        qt = forward(target, Z[s2])[0]
        sel = net(Z[s2])[0] if double else qt
        a2 = np.where(train.mask[s2], sel, -1e9).argmax(1)
        y = rew + (~d) * qt[np.arange(len(j)), a2]
        q, acts = net(Z[s])
        g = np.zeros_like(q)
        g[np.arange(len(j)), act] = np.clip(q[np.arange(len(j)), act] - y, -0.5, 0.5) / len(j)
        net.update(acts, g)
        if it % 200 == 0:
            target = net.copy_params()
        if it % 250 == 0:
            best.offer(MLPPolicy(net.copy_params(), mean, std, "double_dqn" if double else "dqn"))
    return best.policy

def _softmax(logits, mask):
    z = np.where(mask, logits, -1e9)
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)

def ppo(train, val, lam, seed=0, iters=200, envs=512, ent=0.01):
    rng = np.random.default_rng(seed)
    mean, std = _norm(train)
    Z = (train.X - mean) / std
    pi = MLP([Z.shape[1], 64, 64, 6], rng, 2e-3, 0.01)
    vf = MLP([Z.shape[1], 64, 64, 1], rng, 3e-3)
    best = _Best(val, lam)
    for it in range(1, iters + 1):
        cur, alive, steps = rng.choice(train.roots, envs), np.ones(envs, bool), []
        while alive.any():
            i = np.flatnonzero(alive)
            s = cur[i]
            p = _softmax(pi(Z[s])[0], train.mask[s])
            a = (p.cumsum(1) > rng.random((len(s), 1))).argmax(1)
            nxt, r, done = train.step(s, a, lam)
            steps.append((i, s, a, r, p[np.arange(len(s)), a]))
            cur[i] = nxt; alive[i] = ~done
        ret, S, A, G, P = np.zeros(envs), [], [], [], []
        for i, s, a, r, p in reversed(steps):     # Monte Carlo returns (GAE with lambda = 1)
            ret[i] += r
            S.append(s); A.append(a); G.append(ret[i].copy()); P.append(p)
        S, A, G, P = map(np.concatenate, (S, A, G, P))
        adv = G - vf(Z[S])[0][:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(4):
            order = rng.permutation(len(S))
            for j in np.array_split(order, 4):
                logits, acts = pi(Z[S[j]])
                p = _softmax(logits, train.mask[S[j]])
                n = np.arange(len(j))
                ratio = p[n, A[j]] / P[j]
                use = ~(((ratio > 1.2) & (adv[j] > 0)) | ((ratio < 0.8) & (adv[j] < 0)))
                onehot = np.zeros_like(p); onehot[n, A[j]] = 1
                g = -(use * adv[j] * ratio)[:, None] * (onehot - p)
                logp = np.log(p + 1e-12)
                g += ent * p * (logp - (p * logp).sum(1, keepdims=True))
                pi.update(acts, g * train.mask[S[j]] / len(j))
                v, vacts = vf(Z[S[j]])
                vf.update(vacts, (v - G[j, None]) / len(j))
        if it % 10 == 0:
            best.offer(MLPPolicy(pi.copy_params(), mean, std, "ppo"))
    return best.policy

def tabular(train, val, lam, seed=0, sarsa=False, episodes=60000):
    rng = np.random.default_rng(seed)
    medians = {f: float(np.median(train.X[:, FEATURES.index(f)])) for f in BINS}
    keys = [table_key(x, s, medians) for x, s in zip(train.X, train.seqs)]
    Q, N, best = {}, {}, _Best(val, lam)
    q = lambda n: Q.setdefault(keys[n], np.zeros(6))
    def act(n, eps):
        legal = np.flatnonzero(train.mask[n])
        return rng.choice(legal) if rng.random() < eps else legal[q(n)[legal].argmax()]
    for ep in range(1, episodes + 1):
        eps = max(0.05, 1 - ep / (0.5 * episodes))
        n = rng.choice(train.roots); a = act(n, eps); done = False
        while not done:
            m, r, done = train.step(n, a, lam)
            a2 = None if done else act(m, eps)
            boot = 0 if done else (q(m)[a2] if sarsa else q(m)[train.mask[m]].max())
            c = N.setdefault(keys[n], np.zeros(6)); c[a] += 1
            q(n)[a] += max(0.005, c[a] ** -0.7) * (r + boot - q(n)[a])
            n, a = m, a2
        if ep % 5000 == 0:
            best.offer(TablePolicy({k: v.copy() for k, v in Q.items()}, medians, "sarsa" if sarsa else "q_learning"))
    return best.policy

def bandit(train, lam, seed=0, ucb=False, rounds=30000, eps=0.1):
    """Context-free: each arm is a whole pipeline. Learns the best single pipeline."""
    rng = np.random.default_rng(seed)
    arms = pipelines(train)
    R = np.stack([train.reward(train.fixed(a), lam) for a in arms], 1)
    n, v = np.zeros(len(arms)), np.zeros(len(arms))
    for t in range(1, rounds + 1):
        if t <= len(arms):
            a = t - 1
        elif ucb:
            a = int(np.argmax(v + 0.2 * np.sqrt(2 * np.log(t) / n)))
        else:
            a = rng.integers(len(arms)) if rng.random() < eps else int(v.argmax())
        r = R[rng.integers(len(R)), a]
        n[a] += 1; v[a] += (r - v[a]) / n[a]
    return arms[int(v.argmax())]

def rule_router(train, val, lam):
    """Exhaustive one-feature decision rule: fit on train, choose among the top 200 on validation."""
    arms = pipelines(train)
    R = np.stack([train.reward(train.fixed(a), lam) for a in arms], 1)
    cands = []
    for prefix in [(0,), (0, 2), (2,)]:
        ext = [i for i, a in enumerate(arms) if a[:len(prefix)] == prefix]
        X = train.X[train.fixed(prefix)]
        for f, name in enumerate(FEATURES):
            for t in np.unique(np.quantile(X[:, f], np.linspace(0.1, 0.9, 9))):
                high = X[:, f] > t
                lo, hi = R[~high][:, ext].sum(0), R[high][:, ext].sum(0)
                score = (lo.max() + hi.max()) / len(R)
                cands.append((score, len(cands), RouterPolicy(prefix, name, t, arms[ext[lo.argmax()]], arms[ext[hi.argmax()]])))
    best = _Best(val, lam)
    for _, _, p in sorted(cands, key=lambda c: (-c[0], c[1]))[:200]:
        best.offer(p)
    return best.policy
