"""Offline tests: a tiny corpus with fake models, so no downloads are needed."""
import asyncio, json, socket, threading, time
import numpy as np, pytest, pytrec_eval, httpx2, uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from adaptiverag import metrics
from adaptiverag.agents import Env
from adaptiverag.engine import Engine, build_index
from adaptiverag.grounding import check
from adaptiverag.index import InvertedIndex, tokenize
from adaptiverag.pipeline import Session, NAMES, STOP
from adaptiverag.policy import RouterPolicy, from_dict
from adaptiverag.server import build_app, build_server
from adaptiverag.service import Service

DOCS = {"d1": "Statins lower cholesterol and may reduce cancer risk in patients.",
        "d2": "Green tea consumption and breast cancer outcomes in a cohort.",
        "d3": "Exercise improves blood pressure in older adults significantly.",
        "d4": "Dietary fibre intake is linked with lower risk of heart disease."}

class FakeEncoder:
    def __call__(self, texts):
        v = np.zeros((len(texts), 64), np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                v[i, sum(map(ord, tok)) % 64] += 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

class FakeCross:
    def __call__(self, query, texts):
        return np.array([len(set(tokenize(query)) & set(tokenize(t))) for t in texts], float)

@pytest.fixture
def service(tmp_path):
    build_index(DOCS, tmp_path / "idx", FakeEncoder())
    pol = tmp_path / "pol"; pol.mkdir()
    router = RouterPolicy((0,), "q_len", 0.0, (0, 2), (0, 2, 3, 4))
    (pol / "p.json").write_text(json.dumps(dict(lam=0, policy=router.to_dict(), feature_mean=[0] * 27)))
    return Service(Engine(tmp_path / "idx", FakeEncoder(), FakeCross()), pol, tmp_path / "f.db")

def test_metrics_match_trec_eval():
    rng = np.random.default_rng(0)
    docs = [f"d{i}" for i in range(30)]
    for _ in range(20):
        rels = {d: int(rng.integers(0, 3)) for d in rng.choice(docs, 8, replace=False)}
        ranked = list(rng.permutation(docs))[:25]
        run = {"q": {d: float(100 - i) for i, d in enumerate(ranked)}}
        ref = pytrec_eval.RelevanceEvaluator({"q": {k: v for k, v in rels.items()}}, {"ndcg_cut.10", "map"}).evaluate(run)["q"]
        assert metrics.ndcg(ranked, rels) == pytest.approx(ref["ndcg_cut_10"], abs=1e-9)
        assert metrics.average_precision(ranked, rels) == pytest.approx(ref["map"], abs=1e-9)

def test_bm25_matches_formula():
    inv = InvertedIndex.build(["apple banana apple", "banana cherry", "cherry"])
    ids, s = inv.bm25({"appl": 1})
    idf, avg = np.log(1 + 2.5 / 1.5), 2.0
    assert ids.tolist() == [0]
    assert s[0] == pytest.approx(idf * 2 * 1.9 / (2 + 0.9 * (0.6 + 0.4 * 3 / avg)))

def test_every_path_is_legal_and_short(service):
    def visit(s):
        assert len(s.done) <= 4
        with pytest.raises(AssertionError):
            s.step(STOP)
        for a in s.legal():
            if a != STOP:
                c = s.fork(); c.step(a); visit(c)
    visit(Session(service.e, "cancer risk"))

def test_env_rewards_telescope(service):
    nodes = {}
    def visit(s):
        nodes[tuple(s.done)] = dict(x=s.features(), legal=s.legal(), ndcg=0.1 * len(s.done), ap=0.0)
        for a in s.legal():
            if a != STOP:
                c = s.fork(); c.step(a); visit(c)
    visit(Session(service.e, "cancer risk"))
    costs = dict.fromkeys(NAMES, 100.0)
    env = Env({"q": {"nodes": nodes}}, costs)
    n, total = env.roots[0], 0
    for a in (0, 2, 3, 4):
        n2, r, _ = env.step(np.array(n), np.array(a), 0.5)
        n, total = n2, total + r
    assert total == pytest.approx(env.reward(n, 0.5)) == pytest.approx(0.4 - 0.5 * 0.4)
    assert env.terminal[n]

def test_router_roundtrip():
    r = RouterPolicy((0,), "bm25_gap", 0.1, (0,), (0, 2))
    assert from_dict(r.to_dict()).rule() == r.rule()

def test_grounding_flags_numbers_and_negation():
    ev = [("d", "The drug reduced risk by 20 percent in adults.")]
    enc = FakeEncoder()
    assert check([ev[0][1]], ev, enc)[0]["supported"]
    assert not check(["The drug reduced risk by 90 percent in adults."], ev, enc)[0]["supported"]
    assert not check(["The drug never reduced risk by 20 percent in adults."], ev, enc)[0]["supported"]

def test_tools_over_mcp(service):
    async def main():
        async with Client(build_server(service)) as c:
            assert {t.name for t in (await c.list_tools()).tools} == {"search", "explain", "compare_pipelines", "submit_feedback", "answer"}
            found = (await c.call_tool("search", {"query": "statins cancer risk"})).structured_content
            rid = found["results"][0]["result_id"]
            assert (await c.call_tool("explain", {"result_id": rid})).structured_content["decisions"]
            assert (await c.call_tool("compare_pipelines", {"query": "cancer"})).structured_content["pipelines"]
            assert (await c.call_tool("submit_feedback", {"result_id": rid, "rating": 4})).structured_content["stored"]
            assert (await c.call_tool("answer", {"query": "cancer risk"})).structured_content["answer"]
            assert (await c.call_tool("submit_feedback", {"result_id": rid, "rating": 9})).is_error
            assert (await c.call_tool("search", {"query": "  "})).is_error
            assert (await c.call_tool("search", {"query": "zzzz qqqq", "latency_budget": 0})).structured_content["steps"]
    asyncio.run(main())

def test_http_auth_and_health(service):
    key = "k" * 32
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(build_app(service, key), port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True); thread.start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}"
    async def main():
        async with httpx2.AsyncClient() as h:
            assert (await h.get(url + "/health")).json()["documents"] == 4
            assert (await h.post(url + "/mcp", json={})).status_code == 401
            assert (await h.post(url + "/mcp", json={}, headers={"X-API-Key": "wrong"})).status_code == 401
        async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {key}"}) as h:
            async with Client(streamable_http_client(url + "/mcp", http_client=h)) as c:
                r = await c.call_tool("search", {"query": "cancer"})
                assert r.structured_content["results"]
    try:
        asyncio.run(main())
    finally:
        server.should_exit = True; thread.join(5)

def test_public_demo_keeps_mcp_private(service):
    from starlette.testclient import TestClient
    with TestClient(build_app(service, "k" * 32, public_demo=True)) as c:
        assert "AdaptiveRAG" in c.get("/").text
        assert c.get("/demo/search", params={"q": "cancer"}).json()["results"]
        assert c.get("/demo/search", params={"q": ""}).status_code == 400
        assert c.post("/mcp", json={}).status_code == 401
    with TestClient(build_app(service, "k" * 32)) as c:
        assert c.get("/").status_code == 401
