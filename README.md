---
title: AdaptiveRAG
sdk: docker
app_port: 7860
---
# AdaptiveRAG: an MCP search server that learns how hard to search
**[Live demo](https://adaptiverag-project-5w8mr29mckrjjzwpx7pcux.streamlit.app/)** (may need a minute to wake)
## Headline result (NFCorpus test, 323 held-out queries, λ = 0.02 per second)

| method | NDCG@10 | mean latency |
|---|---|---|
| always BM25 | 0.323 | <1 ms |
| always re-rank (BM25 + cross-encoder) | 0.344 | 810 ms |
| hybrid (BM25 + dense + fusion) | 0.353 | 3 ms |
| hybrid + re-rank | 0.354 | 853 ms |
| tuned rule router | 0.360 | 4 ms |
| PPO, 5-seed mean | 0.361 | 3 ms |
| oracle (picks per query using the labels) | 0.436 | 138 ms |

- **PPO does not beat the rule router** (difference in reward +0.001, 95% CI −0.009 to +0.012, p = 0.84). This holds at all six λ.
- PPO beats always-BM25 clearly. Against plain hybrid it is ahead by about 0.008, which is not significant.
- The cross-encoder adds very little over hybrid here, so there is not much for an agent to trade off.
- **It does not transfer well.** On Cranfield without retraining, PPO (0.403) is below hybrid (0.425) and the router (0.412). Tabular Q-learning did better there (0.425), but it was not the agent selected on validation.
- The gap to the oracle shows per-query choice could matter; these features did not capture it. The oracle uses test labels, so it is an upper bound, not a target.

Full tables, significance tests and the plot: [RESULTS.md](RESULTS.md).

## Run it

```bash
pip install -r requirements-dev.txt
python scripts/fetch_assets.py     # needs git and npm; verifies checksums
python scripts/build_index.py
python -m pytest -q
API_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(32))") python -m adaptiverag.server
```

The endpoint is `http://localhost:7860/mcp` (send `X-API-Key` or `Authorization: Bearer`); `/health` is open.
For a local stdio client: `python -m adaptiverag.server --stdio`.

Docker: `docker build -t adaptiverag . && docker run -p 7860:7860 -e API_KEY=... adaptiverag`.
On Hugging Face Spaces, push this repository to a Docker Space and add `API_KEY` as a secret.
Set `ALLOWED_HOSTS` (comma separated) to enable host checking.
Set `PUBLIC_DEMO=1` to serve a public, rate-limited search page at `/`; `/mcp` still needs the key.
Docker Spaces on Hugging Face may require a PRO plan; Google Cloud Run is an alternative.

## Tools

| tool | what it does |
|---|---|
| `search(query, latency_budget)` | runs the policy; budget in ms |
| `explain(result_id)` | BM25 term scores, RM3 terms, cosine, cross-encoder score, rank per step, and why each step was chosen |
| `compare_pipelines(query)` | fixed pipelines vs the agent (latency and overlap, no quality score) |
| `submit_feedback(result_id, rating)` | stores a 1–5 rating; nothing learns from it automatically |
| `answer(query, draft)` | extra tool: extractive cited answer, or a support check on your draft |

## Reproduce the experiments

```bash
python scripts/precompute.py --train 1000   # about 80 min on 1 CPU, resumable (reported run had 1,018 train queries)
python scripts/train_eval.py --tfidf
python scripts/train_eval.py             # every λ, 5 seeds
python scripts/eval_grounding.py
python scripts/inspect_policy.py
python scripts/bench_live.py
python scripts/report.py
```

## Design

- **State (27 features):** query length and term rarity, BM25 and dense score shape, BM25/dense overlap, steps taken.
- **Actions:** BM25, RM3, dense, RRF fusion, re-rank top 20, stop. At most four retrieval steps; re-ranking ends the episode.
- **Reward:** change in NDCG@10 − λ × seconds. Step costs are medians measured on one CPU.
- **Serving:** one policy per λ, chosen on validation. The budget picks λ (≥1.5× re-rank cost → 0; ≥50 ms → 0.02; otherwise 0.16) and masks steps that no longer fit. It is best effort: BM25 always runs.
- **Syllabus:** TF-IDF, BM25, RM3, MiniLM + FAISS, cross-encoder, MAP/NDCG/randomisation test; ε-greedy, UCB, Q-learning, Sarsa, DQN, Double DQN, PPO (the deep agents are NumPy).

## Limitations

- One training corpus (medical) and one machine for timings. Re-measure before trusting the trade-off elsewhere.
- NFCorpus relevance judgments are sparse, and only 1,018 of 2,590 training queries were used.
- Policies lean on shallow cues such as whether the query is phrased as a question (about 11% of training queries).
- The support check is similarity plus number and negation rules, not entailment. It wrongly accepted 7 of 100 same-topic unsupported claims, and paraphrase rejection is unmeasured.
- Rate limiting is per client IP and in memory, so clients behind one proxy share a limit. `result_id`s are lost on restart.
- Stored feedback includes the query text. Latency logs do not.
- Model weights come from the npm package `kontexta-reranker-model@1.1.0` and data from GitHub copies; neither was checked against the original releases. Check the dataset terms (NFCorpus is intended for academic use) before deploying publicly.
