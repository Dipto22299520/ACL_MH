"""Few-shot material for a dialect: fixed anchors + top-k retrieved pairs from Part R.

The retriever is a character n-gram TF-IDF over the Standard side of Part R. It is a
placeholder for the EMNLP pipeline's retriever (guideline §4.3); swap it in here once
that code is provided, and record the change in config `retrieval.method`.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .common import read_jsonl


class Retriever:
    """key: which side of the pair to match the query against (default: the Standard side)."""

    def __init__(self, pairs, ngram_range=(2, 4), key="standard"):
        self.pairs, self.key = pairs, key
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(ngram_range), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([p[key] for p in pairs])

    def top_k(self, query, k, exclude_ids=()):
        sims = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        out, seen_std = [], set()
        for i in sims.argsort()[::-1]:
            p = self.pairs[i]
            if p["pair_id"] in exclude_ids or p[self.key] in seen_std:
                continue
            out.append(dict(p, score=round(float(sims[i]), 4)))
            seen_std.add(p[self.key])
            if len(out) == k:
                break
        return out


def load_anchors(cfg, dialect):
    """Owner-approved anchors: data/anchors/<dialect>.jsonl (written by src.anchors approve)."""
    return read_jsonl(cfg.path("anchors_dir") / f"{dialect}.jsonl")


def load_part_r(cfg, dialect):
    return [p for p in read_jsonl(cfg.path("split_dir") / "R.jsonl") if p["dialect"] == dialect]


class FewShot:
    """Per-dialect few-shot source. mode = 'rag' (anchors + retrieval) or 'none' (smoke only)."""

    def __init__(self, cfg, dialect, allow_none=False):
        self.dialect, self.k = dialect, cfg["retrieval"]["k"]
        self.anchors = load_anchors(cfg, dialect)
        pairs = load_part_r(cfg, dialect)
        n_min = cfg["retrieval"]["n_anchors"]
        missing = []
        if len(self.anchors) < min(3, n_min):
            missing.append(f"{len(self.anchors)} approved anchors (need >= 3)")
        if len(pairs) < self.k:
            missing.append(f"{len(pairs)} Part-R pairs (need >= k={self.k})")
        if missing:
            if not allow_none:
                raise SystemExit(f"[{dialect}] few-shot not ready: " + "; ".join(missing) +
                                 ". Run the split and approve anchors first. Never invent examples.")
            self.mode, self.retriever, self.anchors = "none", None, []
        else:
            self.mode = "rag"
            self.retriever = Retriever(pairs, cfg["retrieval"]["ngram_range"])

    def for_seed(self, seed_text):
        if self.mode == "none":
            return [], []
        anchor_ids = {a["pair_id"] for a in self.anchors}
        return self.anchors, self.retriever.top_k(seed_text, self.k, exclude_ids=anchor_ids)


class VashantorFewShot:
    """Proof of concept only: k pairs retrieved from the Vashantor TRAIN split, no anchors.
    Used before the guideline's R/T split and anchors exist; drafts made with it are silver data."""

    def __init__(self, cfg, dialect):
        from .mt.data import load_split
        self.dialect, self.k, self.anchors, self.mode = dialect, cfg["retrieval"]["k"], [], "rag_vashantor_train"
        self.retriever = Retriever(load_split(cfg, dialect, "train"), cfg["retrieval"]["ngram_range"])

    def for_seed(self, seed_text):
        return [], self.retriever.top_k(seed_text, self.k)
