import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from corpus import load_chunks
from retrieval import Retriever

root = Path(__file__).resolve().parent.parent
chunks = load_chunks(root / "data" / "flask_docs")
qs = [q for q in json.load(open(root / "data" / "eval_questions.json")) if q["answerable"]]
R = Retriever(chunks)
ids = [c.id for c in chunks]
res = {}
for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
    hits = {1: 0, 3: 0, 5: 0}; rr = 0.0; miss = []
    for q in qs:
        top = [ids[i] for i, _ in R.search(q["question"], k=10, mode=mode)]
        rank = next((r for r, c in enumerate(top, 1) if c in q["relevant_chunks"]), None)
        if rank:
            rr += 1 / rank
            for k in hits:
                hits[k] += rank <= k
        else:
            miss.append(q["id"])
    n = len(qs)
    res[mode] = {"hit@1": round(hits[1] / n, 3), "hit@3": round(hits[3] / n, 3), "hit@5": round(hits[5] / n, 3), "mrr": round(rr / n, 3), "not_in_top10": miss}
    print(mode, res[mode])
(root / "results" / "retrieval_metrics.json").write_text(json.dumps({"embedder": R.emb.name, "n_questions": len(qs), "n_chunks": len(chunks), "modes": res}, indent=2))
