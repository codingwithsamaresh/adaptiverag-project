"""MCP server. `python -m adaptiverag.server` serves Streamable HTTP; `--stdio` for local clients."""
import hmac, json, logging, os, sys, time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from .data import ROOT
from .demo import add_demo

log = logging.getLogger("adaptiverag.latency")
if not log.handlers:
    h = logging.StreamHandler(sys.stderr); h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(h); log.setLevel(logging.INFO); log.propagate = False

def build_server(service):
    mcp = MCPServer("AdaptiveRAG", version="0.1.0")

    def run(tool, fn, *args):
        t0, ok = time.perf_counter(), False
        try:
            out = fn(*args); ok = True
            return out
        except ValueError as e:
            raise ToolError(str(e)) from None
        finally:    # query text is deliberately not logged
            log.info(json.dumps(dict(tool=tool, ms=round((time.perf_counter() - t0) * 1000, 1), ok=ok)))

    @mcp.tool()
    def search(query: str, latency_budget: int = 2000) -> dict[str, Any]:
        """Search the corpus. latency_budget is in milliseconds."""
        return run("search", service.search, query, latency_budget)

    @mcp.tool()
    def explain(result_id: str) -> dict[str, Any]:
        """Why a result ranked where it did and why each retrieval step was chosen."""
        return run("explain", service.explain, result_id)

    @mcp.tool()
    def compare_pipelines(query: str) -> dict[str, Any]:
        """Run the fixed pipelines and the learned agent side by side."""
        return run("compare_pipelines", service.compare_pipelines, query)

    @mcp.tool()
    def submit_feedback(result_id: str, rating: int) -> dict[str, Any]:
        """Rate a result from 1 (bad) to 5 (good)."""
        return run("submit_feedback", service.submit_feedback, result_id, rating)

    @mcp.tool()
    def answer(query: str, draft: str | None = None, latency_budget: int = 2000) -> dict[str, Any]:
        """Extractive answer with citations, or, given a draft answer, check each sentence for support."""
        return run("answer", service.answer, query, draft, latency_budget)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request):
        return JSONResponse({"status": "ok", "documents": len(service.e.ids)})

    return mcp

class Guard:
    """Per-client rate limit, plus an API key except on /health and any public demo paths."""
    def __init__(self, app, key, per_minute=60, public=()):
        self.app, self.key, self.per_minute, self.public = app, key.encode(), per_minute, set(public)
        self.hits = defaultdict(deque)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/health":
            headers = dict(scope["headers"])
            given = headers.get(b"x-api-key") or headers.get(b"authorization", b"").removeprefix(b"Bearer ")
            if scope["path"] not in self.public and not hmac.compare_digest(given, self.key):
                return await JSONResponse({"error": "unauthorized"}, 401)(scope, receive, send)
            q, now = self.hits[(scope.get("client") or ("?",))[0]], time.monotonic()
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return await JSONResponse({"error": "rate limited"}, 429)(scope, receive, send)
            q.append(now)
        await self.app(scope, receive, send)

def build_app(service, key, allowed_hosts=None, per_minute=120, public_demo=False):
    if len(key) < 16:
        raise ValueError("API key must be at least 16 characters")
    if allowed_hosts:
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts)
    else:   # public host behind the API key
        security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    mcp = build_server(service)
    if public_demo:
        add_demo(mcp, service)
    app = mcp.streamable_http_app(stateless_http=True, json_response=True,
                                                    transport_security=security, max_request_body_size=65536)
    return Guard(app, key, per_minute, ("/", "/demo/search") if public_demo else ())

def load_service():
    from .engine import Engine
    from .service import Service
    name = os.environ.get("CORPUS", "nfcorpus")
    db = Path(os.environ.get("FEEDBACK_DB", ROOT / "artifacts/feedback.sqlite"))
    return Service(Engine(ROOT / "artifacts/index" / name), ROOT / "artifacts/policies", db)

def main():
    if "--stdio" in sys.argv:
        return build_server(load_service()).run("stdio")
    key = os.environ.get("API_KEY", "")
    if len(key) < 16:
        sys.exit("Set API_KEY (16+ characters) to serve over HTTP.")
    import uvicorn
    hosts = [h for h in os.environ.get("ALLOWED_HOSTS", "").split(",") if h]
    uvicorn.run(build_app(load_service(), key, hosts, public_demo=os.environ.get("PUBLIC_DEMO") == "1"), host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))

if __name__ == "__main__":
    main()
