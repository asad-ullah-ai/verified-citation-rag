# Verified-Citation RAG

Ask a question about the Flask documentation. The model has to answer **with a quote copied from the docs**, and plain code checks that the quote really exists in the passage it cites. No verified quote means no answer. If the docs do not contain the answer, the system should refuse instead of guessing.

The point of the project is not the chatbot. It is the **measurement**: retrieval quality, how often the model invents quotes, and how often it refuses correctly on questions the docs cannot answer.

## How it works

```
question -> BM25 search  --\
                            >-- RRF fusion -> light reranker -> top-k passages -> LLM -> JSON {answerable, answer, citations[quote]}
         -> "dense" search --/                                                              |
                                                                                            v
                                                   code: quote found verbatim in the cited passage?  yes -> show answer + quote
                                                                                                    no  -> block the answer
```

- **Corpus:** 72 pages of the Flask docs (`pallets/flask`, `docs/`, BSD-3-Clause, commit `49943b5`), split by section into 414 chunks. The changelog, license and contributing pages are removed.
- **Search:** my own BM25, plus a "dense" search, fused with reciprocal rank fusion (RRF), then a small reranker (query-term coverage, bigram overlap, title overlap; weights set once by hand, not tuned on the test questions).
- **Dense search here is TF-IDF + truncated SVD (LSA), not a neural embedder.** Hugging Face was not reachable from my build environment. `retrieval.py` has a `SentenceTransformerEmbedder` you can plug in (`Retriever(chunks, SentenceTransformerEmbedder())`), but I have **not** measured it.
- **LLM:** `openai/gpt-oss-120b` through Groq's OpenAI-compatible API. It only produces JSON. Code does the checking.
- **Quote check:** after whitespace normalisation, the quote must appear exactly in the passage the model cited, and be 4 to 70 words long. A fabricated quote is dropped; if nothing survives, the answer is blocked (`REFUSED_UNVERIFIED`). Answers that mention identifiers not found in the passages get a warning.
- An empty model reply is retried once instead of being counted as a refusal (I hit this bug in an earlier project: empty replies were silently lowering the score).

## Evaluation set

`data/eval_questions.json`: 50 questions I wrote myself.

- 36 answerable. Each has a gold quote copied from the docs (a test checks every gold quote exists in the corpus). Questions are worded differently from the docs on purpose.
- 14 unanswerable (Kubernetes, OAuth2, JWT, Docker, GraphQL and so on). I grepped the corpus to make sure those topics are not covered.
- A chunk counts as relevant if it contains the gold quote, so duplicate pages (the nginx and Apache "Domain Name" sections are identical) are handled fairly.

## Results

### Retrieval (measured, 36 answerable questions, offline, reproducible)

| Mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.694 | 0.889 | 0.917 | 0.789 |
| "Dense" (LSA) | 0.667 | 0.861 | 0.917 | 0.774 |
| Hybrid (RRF) | 0.694 | 0.861 | 0.944 | 0.790 |
| Hybrid + rerank | 0.750 | 0.889 | 0.972 | 0.834 |

BM25 alone misses 2 of 36 questions in the top 10; the hybrid modes miss none. With 36 questions, one question is about 2.8 points, so small differences between modes are within noise. Reproduce: `python src/eval_retrieval.py`.

### Generation, citation checking and refusal (one run, `openai/gpt-oss-120b` via Groq, temperature 0, k=4 passages)

| Measure | Result |
|---|---|
| Answerable questions answered with a quote that code verified | 35 / 36 |
| ...and the verified quote matches the gold quote (token overlap >= 0.6) | 32 / 36 (88.9%) |
| Answered, verified quote, but different from the gold quote | 3 (checked by hand below: 1 right answer with another valid quote, 1 incomplete, 1 only partly supported) |
| Answerable questions refused | 1 |
| Unanswerable questions correctly refused | 14 / 14 |
| Unanswerable questions wrongly answered | 0 |
| Quotes the model produced | 42 |
| Quotes rejected by the code because they were not in the passage | 3 (7.1%) |
| Answers with identifiers not found in the passages | 0 |
| Unreadable model replies | 0 |

### The 5 questions that were not clean (checked by hand)

| Q | What happened | Type |
|---|---|---|
| A02 "How many processes does Waitress run with?" | The answer sentence is in the Waitress intro chunk, which was **not** in the top 4 passages, so the model refused. | Retrieval miss; the refusal itself was the right behaviour |
| A07 "Why is the application object explicit?" | The model wrote a four-part answer, but the only quote that passed the check supports just one part (the `__name__` point). The two quotes for the other parts were rejected. | Verified quote does not cover the whole answer |
| A27 "Which libraries does Flask depend on?" | Answered "Werkzeug and Jinja" from a different passage and left out Click. Quote is real, answer is incomplete. | Incomplete answer, real quote |
| A32 "Which form encoding for file uploads?" | Correct answer (`multipart/form-data`) with a valid quote from another passage, so the automatic gold match said "wrong". | Metric too strict; answer was right |
| A22 "Request context in the flask shell?" | Correct. One extra quote was rejected because it glued two separate code lines together. | Rejection was correct |

My manual reading: about 33 of 36 answers were right and supported, 1 was incomplete, 1 was only partly supported, and 1 was a safe refusal after a retrieval miss. This is my own judgement on 36 questions, not an automatic score.

The 3 rejected quotes were all **stitched fragments** (joined with "..." or two lines glued together), not invented facts. The check is deliberately strict, so a real improvement is to verify each fragment of a "..." quote separately. I did not change the checker after seeing these results, so the numbers above are from the original version.

**Biggest real weakness:** a quote can be real and still not support the whole answer (A07). Checking that the quote exists is not the same as checking the answer is right.

What this shows: in this run the model invented or altered a quote about 1 time in 14, and the code caught every such case, so no unverified answer reached the user. It refused all 14 questions that the docs cannot answer.

What it does not show: this is **one run** on 50 questions I wrote, with one model. 14/14 refusals is a small sample, and these refusals are for topics clearly absent from the docs, not for tricky near-misses. "Matches gold quote" is a strict automatic check, so the 32/36 figure may understate answers that are right but quote a different sentence. Raw model replies are saved (`results/model_outputs.jsonl`), and `python src/eval_generation.py --replay` re-scores them without the API.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 27 tests, no API key needed
streamlit run app.py                # search-only without a key; add a Groq key in the sidebar for answers
python src/eval_retrieval.py        # retrieval table above
GROQ_API_KEY=... python src/eval_generation.py
```

## Limits (please read)

- 36 + 14 questions written by one person. Small, and not independent of the author's idea of what is answerable.
- One corpus (Flask docs), one LLM, one prompt.
- The "dense" search is LSA, not a neural embedder, and the reranker is a hand-built heuristic, not a cross-encoder.
- Quote verification proves the quote exists in the passage, **not** that the written answer is a correct reading of it. The unsupported-term warning is a weak extra check.
- Unanswerable questions are topics clearly absent from the docs. Hard near-miss questions are not covered.
- Docs content is BSD-3-Clause (Pallets); code here is MIT.
