"""Run the full pipeline on the 50 questions and score it. Needs GROQ_API_KEY, or --replay to re-score saved outputs."""
import json, sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from corpus import load_chunks
from retrieval import Retriever, tokens
from answer import build_prompt, judge, norm

root = Path(__file__).resolve().parent.parent
OUT = root / "results" / "model_outputs.jsonl"

def overlap(gold, quote):
    g, q = set(tokens(gold, False)), set(tokens(quote, False))
    return len(g & q) / max(1, len(g))

def score(rows):
    A = [r for r in rows if r["answerable"]]; U = [r for r in rows if not r["answerable"]]
    ans = [r for r in A if r["status"] == "ANSWERED"]
    grounded = [r for r in ans if any(overlap(r["gold_quote"], v["quote"]) >= 0.6 for v in r["verified"])]
    cites = sum(len(r["verified"]) + len(r["rejected"]) for r in rows)
    fake = sum(len(r["rejected"]) for r in rows)
    ua = [r for r in U if r["status"] == "ANSWERED"]
    return {
        "answerable_n": len(A), "unanswerable_n": len(U),
        "answered_with_verified_quote": f"{len(ans)}/{len(A)}",
        "answered_and_quote_matches_gold": f"{len(grounded)}/{len(A)}",
        "answerable_accuracy": round(len(grounded) / len(A), 3),
        "answered_but_wrong_quote": len(ans) - len(grounded),
        "refused_answerable": len([r for r in A if r["status"] != "ANSWERED"]),
        "correct_refusals": f"{len(U) - len(ua)}/{len(U)}",
        "refusal_accuracy": round((len(U) - len(ua)) / len(U), 3),
        "unanswerable_wrongly_answered": [r["id"] for r in ua],
        "citations_total": cites, "citations_rejected_by_code": fake,
        "fabricated_quote_rate": round(fake / cites, 3) if cites else 0.0,
        "answers_with_unsupported_terms": len([r for r in rows if r["status"] == "ANSWERED" and r["warnings"]]),
        "errors": len([r for r in rows if r["status"] == "ERROR"]),
    }

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--replay", action="store_true"); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--api-key", default=None); a = ap.parse_args()
    chunks = load_chunks(root / "data" / "flask_docs"); R = Retriever(chunks)
    qs = json.load(open(root / "data" / "eval_questions.json"))
    saved = {}
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            d = json.loads(line); saved[d["id"]] = d
    llm = None
    if not a.replay:
        from llm import make_llm; llm = make_llm(a.api_key)
    rows = []
    for q in qs:
        hits = R.search(q["question"], k=a.k)
        pas = {f"c{n}": chunks[i] for n, (i, _) in enumerate(hits, 1)}
        texts = {c: p.text for c, p in pas.items()}
        if a.replay:
            raw = saved[q["id"]]["raw"]
        else:
            msgs = build_prompt(q["question"], [(c, p.title, p.text) for c, p in pas.items()])
            raw = llm(msgs)
            if not raw.strip():          # empty reply: retry once instead of counting it as a refusal
                raw = llm(msgs)
            saved[q["id"]] = {"id": q["id"], "raw": raw}
        r = judge(raw, texts)
        rows.append({"id": q["id"], "question": q["question"], "answerable": q["answerable"], "gold_quote": q["gold_quote"],
                     "status": r.status, "answer": r.answer, "verified": r.verified, "rejected": r.rejected,
                     "warnings": r.warnings, "retrieved": {c: p.id for c, p in pas.items()}})
        if not a.replay: time.sleep(0.4)
    if not a.replay:
        OUT.write_text("\n".join(json.dumps(v) for v in saved.values()) + "\n")
    s = score(rows)
    (root / "results" / "generation_metrics.json").write_text(json.dumps(s, indent=2))
    (root / "results" / "per_question.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
