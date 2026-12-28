"""Streamlit front end for the AdaptiveRAG search service."""
import subprocess, sys, tempfile
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

@st.cache_resource(show_spinner="First start: downloading models and building the index (a few minutes)…")
def load():
    if not (ROOT / "artifacts/index/nfcorpus/costs.json").exists():
        for script in ("fetch_assets.py", "build_index.py"):
            subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)
    from adaptiverag.engine import Engine
    from adaptiverag.service import Service
    return Service(Engine(ROOT / "artifacts/index/nfcorpus"), ROOT / "artifacts/policies",
                   Path(tempfile.gettempdir()) / "feedback.sqlite")

st.title("AdaptiveRAG")
st.write("An agent picks retrieval steps for each query. Corpus: NFCorpus medical abstracts. Not medical advice.")
service = load()
query = st.text_input("Query", "Do statins lower the risk of breast cancer?", max_chars=300)
mode = st.radio("Latency budget", ["Fast (200 ms)", "Thorough (3 s)"], horizontal=True)
if st.button("Search", type="primary") and query.strip():
    out = service.search(query, 200 if mode.startswith("Fast") else 3000, 5)
    st.caption(f"Steps: {' → '.join(out['steps'])} · {out['latency_ms']:.0f} ms")
    for hit in out["results"]:
        st.markdown(f"**{hit['rank']}. {hit['doc_id']}**")
        st.text(hit["snippet"] + "…")
