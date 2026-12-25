import json
from pathlib import Path
import numpy as np
from .index import InvertedIndex, DenseIndex
from .models import Encoder, CrossEncoder

class Engine:
    def __init__(self, path, encoder=None, cross=None):
        path = Path(path)
        self.encoder, self.cross = encoder or Encoder(), cross or CrossEncoder()
        store = json.loads((path / "docs.json").read_text())
        self.ids, self.texts = store["ids"], store["texts"]
        self.inv, self.dense = InvertedIndex.load(path), DenseIndex.load(path)
        costs = path / "costs.json"
        self.costs = json.loads(costs.read_text()) if costs.exists() else {}

    def encode(self, text):
        return self.encoder([text])[0]

    def rerank(self, query, docs):
        return self.cross(query, [self.texts[d] for d in docs])

def build_index(docs, path, encoder=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ids, texts = list(docs), list(docs.values())
    (path / "docs.json").write_text(json.dumps({"ids": ids, "texts": texts}))
    InvertedIndex.build(texts).save(path)
    DenseIndex.build((encoder or Encoder())(texts)).save(path)
