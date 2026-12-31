"""Hybrid retrieval: BM25 + dense (LSA by default) fused with RRF, then a light reranker."""
from __future__ import annotations
import math, re
from collections import Counter
import numpy as np

STOP = set("a an the of to in on for and or is are was were be been do does did can could i my me we you your it its "
           "this that these those with as at by from how what which who when where why should would will use using "
           "into not no than then so if there their about".split())

def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w

def tokens(text: str, drop_stop: bool = True):
    ws = re.findall(r"[a-z0-9_]+", text.lower())
    return [stem(w) for w in ws if not (drop_stop and w in STOP)]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], float)
        self.avg = self.len.mean()
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q):
        out = np.zeros(len(self.tf))
        for t in set(q):
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


class LSAEmbedder:
    """Offline 'dense' embeddings: TF-IDF + truncated SVD. Swap for SentenceTransformerEmbedder on Colab."""
    name = "lsa"
    def __init__(self, dims=128):
        self.dims = dims
    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(tokenizer=tokens, lowercase=False, sublinear_tf=True, token_pattern=None, ngram_range=(1, 2), min_df=1)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(min(self.dims, X.shape[1] - 1), random_state=0).fit(X)
        return self.encode(texts)
    def encode(self, texts):
        Z = self.svd.transform(self.vec.transform(texts))
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


class SentenceTransformerEmbedder:
    name = "sentence-transformers"
    def __init__(self, model="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
    def fit(self, texts):
        return self.encode(texts)
    def encode(self, texts):
        return np.asarray(self.m.encode(list(texts), normalize_embeddings=True))


def rrf(rank_lists, k=60):
    s = Counter()
    for ranks in rank_lists:
        for r, i in enumerate(ranks):
            s[i] += 1.0 / (k + r + 1)
    return s


class Retriever:
    def __init__(self, chunks, embedder=None):
        self.chunks = chunks
        self.texts = [f"{c.title}\n{c.text}" for c in chunks]
        self.toks = [tokens(t) for t in self.texts]
        self.bm25 = BM25(self.toks)
        self.emb = embedder or LSAEmbedder()
        self.D = self.emb.fit(self.texts)

    def _bm25(self, q): return self.bm25.scores(tokens(q))
    def _dense(self, q): return self.D @ self.emb.encode([q])[0]

    def search(self, q, k=5, mode="hybrid_rerank", pool=20):
        if mode == "bm25":
            sc = self._bm25(q); order = np.argsort(-sc)[:k]; return [(int(i), float(sc[i])) for i in order]
        if mode == "dense":
            sc = self._dense(q); order = np.argsort(-sc)[:k]; return [(int(i), float(sc[i])) for i in order]
        b = np.argsort(-self._bm25(q))[:pool]; d = np.argsort(-self._dense(q))[:pool]
        fused = rrf([list(b), list(d)])
        cand = [i for i, _ in fused.most_common(pool)]
        if mode == "hybrid":
            return [(int(i), float(fused[i])) for i in cand[:k]]
        return self._rerank(q, cand, fused)[:k]

    def _rerank(self, q, cand, fused):
        qt = [t for t in tokens(q)]
        qset = set(qt)
        qbi = set(zip(qt, qt[1:]))
        top = max(fused.values())
        out = []
        for i in cand:
            ct = self.toks[i]; cset = set(ct)
            cov = len(qset & cset) / max(1, len(qset))
            bi = len(qbi & set(zip(ct, ct[1:]))) / max(1, len(qbi))
            tt = set(tokens(self.chunks[i].title))
            title = len(qset & tt) / max(1, len(tt))
            out.append((int(i), 0.5 * fused[i] / top + 0.35 * cov + 0.1 * bi + 0.05 * title))
        return sorted(out, key=lambda x: -x[1])
