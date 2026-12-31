"""Answer a question from retrieved chunks. The model must quote; plain code verifies the quote."""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field

MIN_QUOTE_WORDS, MAX_QUOTE_WORDS = 4, 70

SYSTEM = """You answer questions about the Flask documentation using ONLY the numbered passages given.
Reply with one JSON object and nothing else:
{"answerable": true or false,
 "answer": "short answer in your own words (empty if not answerable)",
 "citations": [{"chunk": "c1", "quote": "text copied EXACTLY from that passage"}]}
Rules:
- If the passages do not contain the answer, set answerable to false, answer to "", citations to [].
- Every citation quote must be copied character for character from the passage it names (4 to 70 words).
- Never use knowledge from outside the passages. Do not guess."""


def norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


def build_prompt(question: str, passages: list[tuple[str, str, str]]):
    body = "\n\n".join(f"[{cid}] ({title})\n{text}" for cid, title, text in passages)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Passages:\n\n{body}\n\nQuestion: {question}"}]


def parse_json(raw: str):
    if not raw or not raw.strip():
        return None
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def verify_quote(quote: str, chunk_text: str) -> bool:
    q = norm(quote)
    if not (MIN_QUOTE_WORDS <= len(q.split()) <= MAX_QUOTE_WORDS):
        return False
    return q.strip(" .") in norm(chunk_text)


@dataclass
class Result:
    status: str                      # ANSWERED | REFUSED_MODEL | REFUSED_UNVERIFIED | ERROR
    answer: str = ""
    verified: list = field(default_factory=list)     # [{"chunk","quote"}]
    rejected: list = field(default_factory=list)     # quotes that failed verification
    warnings: list = field(default_factory=list)
    raw: str = ""


IDENT = re.compile(r"`([^`]+)`|\b([A-Za-z_]+_[A-Za-z_0-9]+|[A-Z][a-z]+[A-Z]\w+|\w+\(\))")

def unsupported_terms(answer: str, passages_text: str):
    hay = norm(passages_text).lower()
    out = []
    for m in IDENT.finditer(answer):
        t = (m.group(1) or m.group(2) or "").strip("() ").lower()
        if len(t) > 2 and t not in hay:
            out.append(t)
    return sorted(set(out))


def judge(raw: str, passages: dict[str, str]) -> Result:
    data = parse_json(raw)
    if data is None or not isinstance(data, dict):
        return Result("ERROR", raw=raw)
    if not data.get("answerable"):
        return Result("REFUSED_MODEL", raw=raw)
    good, bad = [], []
    for c in data.get("citations") or []:
        cid, quote = str(c.get("chunk", "")).strip().strip("[]"), str(c.get("quote", ""))
        (good if cid in passages and verify_quote(quote, passages[cid]) else bad).append({"chunk": cid, "quote": quote})
    if not good:
        return Result("REFUSED_UNVERIFIED", rejected=bad, raw=raw)
    answer = str(data.get("answer", "")).strip()
    warn = unsupported_terms(answer, " ".join(passages.values()))
    return Result("ANSWERED", answer, good, bad, [f"term not in passages: {w}" for w in warn], raw)


def answer_question(question, retriever, llm, k=4, retries=1, mode="hybrid_rerank"):
    hits = retriever.search(question, k=k, mode=mode)
    passages = {f"c{n}": retriever.chunks[i] for n, (i, _) in enumerate(hits, 1)}
    msgs = build_prompt(question, [(cid, c.title, c.text) for cid, c in passages.items()])
    texts = {cid: c.text for cid, c in passages.items()}
    res = None
    for _ in range(retries + 1):
        raw = llm(msgs)
        res = judge(raw, texts)
        if res.status != "ERROR":
            break
    return res, {cid: c.id for cid, c in passages.items()}
