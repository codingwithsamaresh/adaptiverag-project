"""Heuristic support check: embedding similarity plus number and negation tests. This is NOT entailment."""
import re

NEG = re.compile(r"\b(no|not|never|without|cannot|none|neither|nor)\b|n't\b", re.I)
THRESHOLD = 0.6

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(s.strip()) > 20]

def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))

def check(claims, evidence, encoder, threshold=THRESHOLD):
    """evidence: list of (doc_id, sentence)."""
    if not claims or not evidence:
        return [dict(claim=c, supported=False, reasons=["no evidence"]) for c in claims]
    sims = encoder(claims) @ encoder([s for _, s in evidence]).T
    out = []
    for c, row in zip(claims, sims):
        i = int(row.argmax())
        doc, best = evidence[i]
        reasons = []
        if row[i] < threshold:
            reasons.append("no sufficiently similar source sentence")
        if numbers(c) - numbers(best):
            reasons.append("number not in the closest source sentence")
        if bool(NEG.search(c)) != bool(NEG.search(best)):
            reasons.append("negation differs from the closest source sentence")
        out.append(dict(claim=c, supported=not reasons, reasons=reasons, similarity=round(float(row[i]), 3),
                        source_doc=doc, source_sentence=best))
    return out
