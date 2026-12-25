"""Public read-only search page (enabled with PUBLIC_DEMO=1). The MCP endpoint still needs the key."""
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AdaptiveRAG demo</title>
<style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui;max-width:720px;margin:2rem auto;padding:0 1rem}
input,select,button{font:inherit;padding:.4rem}input{width:100%;box-sizing:border-box}li{margin:.8rem 0}small{opacity:.7}</style>
<h1>AdaptiveRAG</h1>
<p>An agent picks retrieval steps for each query. Corpus: NFCorpus (medical abstracts). Not medical advice.</p>
<input id="q" value="Do statins lower the risk of breast cancer?" maxlength="300">
<p><select id="b"><option value="200">Fast (200 ms budget)</option><option value="3000">Thorough (3 s budget)</option></select>
<button id="go">Search</button></p><p id="info" role="status"></p><ol id="out"></ol>
<script>
const $=id=>document.getElementById(id);
async function run(){
  $("info").textContent="Searching…";$("out").replaceChildren();
  try{
    const r=await fetch("demo/search?"+new URLSearchParams({q:$("q").value,budget:$("b").value}));
    const d=await r.json();
    if(!r.ok) throw new Error(d.error);
    $("info").textContent="Steps: "+d.steps.join(" → ")+" · "+d.latency_ms+" ms";
    for(const h of d.results){
      const li=document.createElement("li"),id=document.createElement("small");
      id.textContent=h.doc_id+" ";li.append(id,h.snippet+"…");$("out").append(li);
    }
  }catch(e){$("info").textContent="Error: "+e.message}
}
$("go").onclick=run;$("q").onkeydown=e=>{if(e.key==="Enter")run()};
</script>"""

def add_demo(mcp, service):
    @mcp.custom_route("/", methods=["GET"])
    async def page(request):
        return HTMLResponse(PAGE)

    @mcp.custom_route("/demo/search", methods=["GET"])
    async def search(request):
        query = request.query_params.get("q", "")[:300]
        budget = 3000 if request.query_params.get("budget") == "3000" else 200
        try:
            return JSONResponse(await run_in_threadpool(service.search, query, budget, 5))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, 400)
