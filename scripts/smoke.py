"""Start against the real index and call every tool through an in-memory MCP client."""
import asyncio, json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["FEEDBACK_DB"] = tempfile.mktemp()
from mcp import Client
from adaptiverag.server import build_server, load_service

async def main():
    service = load_service()
    print("host step costs (ms):", {k: round(v, 1) for k, v in service.cost.items()})
    async with Client(build_server(service)) as c:
        async def call(name, **kw):
            r = await c.call_tool(name, kw)
            assert not r.is_error, r.content
            return r.structured_content
        q = "Do statins lower the risk of breast cancer?"
        for budget in (10, 200, 3000):
            r = await call("search", query=q, latency_budget=budget)
            print(budget, r["steps"], r["latency_ms"], r["within_budget"], [h["doc_id"] for h in r["results"][:3]])
        rid = r["results"][0]["result_id"]
        print(json.dumps(await call("explain", result_id=rid), indent=1)[:2200])
        cmp = await call("compare_pipelines", query=q)
        print({k: (v["latency_ms"], v["overlap_with_agent_top10"]) for k, v in cmp["pipelines"].items()})
        print(await call("submit_feedback", result_id=rid, rating=5))
        print((await call("answer", query=q))["answer"][:500])
        print((await call("answer", query=q, draft="Statins cure 97 percent of all breast cancers."))["grounding"][0]["reasons"])
asyncio.run(main())
