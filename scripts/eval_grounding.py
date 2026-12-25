"""How often does the support check wrongly accept a sentence that is NOT in the evidence? (NFCorpus test)"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptiverag import data
from adaptiverag.engine import Engine
from adaptiverag.grounding import check, sentences

engine = Engine(ROOT / "artifacts/index/nfcorpus")
_, queries, splits = data.nfcorpus()
rng = random.Random(0)
accepted, total = {"random_document": 0, "same_topic_rank_10_to_30": 0}, {"random_document": 0, "same_topic_rank_10_to_30": 0}
for q in rng.sample(sorted(splits["test"]), 100):
    ids = engine.dense.search(engine.encode(queries[q]), 30)[0]
    evidence = [(engine.ids[d], s) for d in ids[:3] for s in sentences(engine.texts[d])]
    for kind, pool in (("random_document", range(len(engine.ids))), ("same_topic_rank_10_to_30", ids[10:])):
        d = rng.choice([d for d in pool if d not in ids[:3]])
        claim = rng.choice(sentences(engine.texts[d]) or [engine.texts[d]])
        accepted[kind] += check([claim], evidence, engine.encoder)[0]["supported"]
        total[kind] += 1
out = {k: dict(wrongly_accepted=accepted[k], claims=total[k]) for k in total}
(ROOT / "artifacts/grounding.json").write_text(json.dumps(out))
print(out)
