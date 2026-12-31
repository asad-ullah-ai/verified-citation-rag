import json, re
from pathlib import Path
import pytest
from corpus import load_chunks
from retrieval import Retriever, BM25, tokens, rrf
from answer import verify_quote, judge, answer_question, parse_json, norm, unsupported_terms
import eval_generation as eg

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = load_chunks(ROOT / "data" / "flask_docs")
QS = json.load(open(ROOT / "data" / "eval_questions.json"))

@pytest.fixture(scope="module")
def R(): return Retriever(CHUNKS)

# ---- corpus ----
def test_corpus_size_and_unique_ids():
    assert len(CHUNKS) > 300
    assert len({c.id for c in CHUNKS}) == len(CHUNKS)
    assert all(len(c.text.split()) >= 25 for c in CHUNKS)

def test_cleaning_removes_sphinx_roles():
    assert not any(":class:`" in c.text or ":func:`" in c.text for c in CHUNKS)

# ---- eval set integrity ----
def test_eval_set_shape():
    assert len(QS) == 50 and sum(q["answerable"] for q in QS) == 36

def test_every_gold_quote_is_in_corpus():
    texts = [norm(c.text) for c in CHUNKS]
    for q in QS:
        if q["answerable"]:
            assert any(norm(q["gold_quote"]) in t for t in texts), q["id"]
            assert q["relevant_chunks"]

# ---- retrieval ----
def test_tokens_drop_stopwords_and_stem():
    assert tokens("How do the servers run?") == ["server", "run"]

def test_bm25_prefers_matching_doc():
    docs = [tokens("apple banana"), tokens("gunicorn worker process"), tokens("cat dog")]
    s = BM25(docs).scores(tokens("gunicorn process"))
    assert s.argmax() == 1 and s[0] == 0

def test_rrf_rewards_agreement():
    s = rrf([[1, 2, 3], [1, 3, 2]])
    assert s.most_common(1)[0][0] == 1

@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_search_modes_return_k(R, mode):
    out = R.search("how do I run the development server", k=5, mode=mode)
    assert len(out) == 5 and all(isinstance(i, int) for i, _ in out)

def test_retrieval_regression_hit_at_5(R):
    ids = [c.id for c in CHUNKS]; qs = [q for q in QS if q["answerable"]]
    hit = sum(any(ids[i] in q["relevant_chunks"] for i, _ in R.search(q["question"], k=5)) for q in qs)
    assert hit / len(qs) >= 0.9

# ---- quote verification ----
P = "Gunicorn should not be run as root because it would cause your\napplication code to run as root, which is not secure."

def test_verify_quote_exact_and_whitespace():
    assert verify_quote("Gunicorn should not be run as root because it would cause your application code to run as root", P)

def test_verify_quote_rejects_fabrication():
    assert not verify_quote("Gunicorn must always be run as root for speed", P)

def test_verify_quote_rejects_too_short():
    assert not verify_quote("run as root", P)

def test_verify_quote_is_case_sensitive():
    assert not verify_quote("gunicorn should not be run as root because it would cause", P)

def test_parse_json_with_fences_and_garbage():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("no json here") is None and parse_json("") is None

def _raw(answerable=True, cites=None, answer="Do not run as root."):
    return json.dumps({"answerable": answerable, "answer": answer, "citations": cites or []})

def test_judge_answered_with_verified_quote():
    q = "Gunicorn should not be run as root because it would cause your application code"
    r = judge(_raw(cites=[{"chunk": "c1", "quote": q}]), {"c1": P})
    assert r.status == "ANSWERED" and len(r.verified) == 1 and not r.rejected

def test_judge_fabricated_quote_is_refused_not_answered():
    r = judge(_raw(cites=[{"chunk": "c1", "quote": "Gunicorn is always safe to run as the root user here"}]), {"c1": P})
    assert r.status == "REFUSED_UNVERIFIED" and len(r.rejected) == 1

def test_judge_keeps_good_citation_drops_bad_one():
    good = "Gunicorn should not be run as root because it would cause your application code"
    r = judge(_raw(cites=[{"chunk": "c1", "quote": good}, {"chunk": "c1", "quote": "totally invented sentence about nothing at all"}]), {"c1": P})
    assert r.status == "ANSWERED" and len(r.verified) == 1 and len(r.rejected) == 1

def test_judge_unknown_chunk_id_rejected():
    r = judge(_raw(cites=[{"chunk": "c9", "quote": "Gunicorn should not be run as root because it would cause"}]), {"c1": P})
    assert r.status == "REFUSED_UNVERIFIED"

def test_judge_model_refusal_and_bad_json():
    assert judge(_raw(answerable=False), {"c1": P}).status == "REFUSED_MODEL"
    assert judge("sorry, cannot", {"c1": P}).status == "ERROR"

def test_answerable_true_without_citations_is_not_accepted():
    assert judge(_raw(cites=[]), {"c1": P}).status == "REFUSED_UNVERIFIED"

def test_unsupported_terms_flag_invented_identifier():
    assert "magic_flag" in unsupported_terms("Set `magic_flag` to true.", P)
    assert unsupported_terms("Do not run it as root.", P) == []

def test_empty_reply_is_retried_not_counted_as_refusal(R):
    calls = []
    def llm(msgs):
        calls.append(1)
        return "" if len(calls) == 1 else _raw(answerable=False)
    res, _ = answer_question("how do I run the server", R, llm)
    assert len(calls) == 2 and res.status == "REFUSED_MODEL"

def test_prompt_contains_numbered_passages_and_question(R):
    seen = {}
    def llm(msgs): seen["m"] = msgs; return _raw(answerable=False)
    answer_question("what is a blueprint", R, llm, k=3)
    user = seen["m"][1]["content"]
    assert "[c1]" in user and "[c3]" in user and "what is a blueprint" in user

# ---- scoring ----
def _row(id, ans, status, gold=None, ver=(), rej=()):
    return dict(id=id, answerable=ans, status=status, gold_quote=gold, verified=[{"chunk": "c1", "quote": q} for q in ver],
                rejected=[{"chunk": "c1", "quote": q} for q in rej], warnings=[])

def test_score_counts():
    rows = [
        _row("A1", True, "ANSWERED", "never run gunicorn as root", ver=["never run gunicorn as root"]),
        _row("A2", True, "ANSWERED", "waitress buffers streaming requests", ver=["something else entirely different"]),
        _row("A3", True, "REFUSED_UNVERIFIED", "x y z", rej=["fake fake fake fake"]),
        _row("U1", False, "REFUSED_MODEL"),
        _row("U2", False, "ANSWERED", ver=["some quote here"]),
    ]
    s = eg.score(rows)
    assert s["answered_and_quote_matches_gold"] == "1/3" and s["answered_but_wrong_quote"] == 1
    assert s["correct_refusals"] == "1/2" and s["unanswerable_wrongly_answered"] == ["U2"]
    assert s["citations_rejected_by_code"] == 1 and s["citations_total"] == 4
