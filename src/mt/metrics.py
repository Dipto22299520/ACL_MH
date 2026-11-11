"""MT metrics: SacreBLEU, chrF++, CER, exact match, ROUGE-1/2/L, with bootstrap 95% CIs.

Hypotheses and references both go through the same normalize() before scoring, so every
system (fine-tuned or API) is scored the same way.

ROUGE: Google's rouge_score with a whitespace tokenizer. Its default tokenizer keeps only
[a-z0-9] and scores any Bangla pair as 0 (checked 2026-11-08), and its stemmer is English-only,
so both are replaced. Scores are sentence-level F1 averaged over the test set, x100.
"""
import random
import re

import sacrebleu
from rouge_score import rouge_scorer

from .textnorm import normalize

_PUNCT = re.compile(r"[।॥,.!?;:\"'()\[\]{}\-–—…‘’“”/]")


class _BanglaTokenizer:
    def tokenize(self, text):
        return _PUNCT.sub(" ", text).split()


_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False, tokenizer=_BanglaTokenizer())
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


def rouge(hyps, refs, n_boot=1000, seed=2027):
    """Sentence-level ROUGE F1 averaged over the set (x100), with bootstrap 95% CIs. Inputs are normalised here."""
    per = [_ROUGE.score(normalize(r), normalize(h)) for h, r in zip(hyps, refs)]  # score(target, prediction)
    cols = {k: [100 * s[k].fmeasure for s in per] for k in ROUGE_KEYS}
    n = len(per)
    out = {k: round(sum(v) / n, 2) for k, v in cols.items()}
    if n_boot:
        rng = random.Random(seed)
        idx = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
        for k, v in cols.items():
            means = sorted(sum(v[i] for i in ix) / n for ix in idx)
            out[f"{k}_ci95"] = [round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot) - 1], 2)]
    return out


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _scores(h, r):
    return {
        "bleu": sacrebleu.corpus_bleu(h, [r]).score,
        "chrf++": sacrebleu.corpus_chrf(h, [r], word_order=2).score,
        "cer": 100 * sum(levenshtein(x, y) for x, y in zip(h, r)) / max(1, sum(len(y) for y in r)),
        "exact": 100 * sum(x == y for x, y in zip(h, r)) / max(1, len(r)),
    }


def score(hyps, refs, n_boot=1000, seed=2027):
    h = [normalize(x) for x in hyps]
    r = [normalize(x) for x in refs]
    out = {k: round(v, 2) for k, v in _scores(h, r).items()}
    rng = random.Random(seed)
    boots = {"bleu": [], "chrf++": []}
    n = len(h)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        hh, rr = [h[i] for i in idx], [r[i] for i in idx]
        boots["bleu"].append(sacrebleu.corpus_bleu(hh, [rr]).score)
        boots["chrf++"].append(sacrebleu.corpus_chrf(hh, [rr], word_order=2).score)
    for k, v in boots.items():
        v.sort()
        out[f"{k}_ci95"] = [round(v[int(0.025 * n_boot)], 2), round(v[int(0.975 * n_boot) - 1], 2)]
    out.update(rouge(hyps, refs, n_boot=n_boot, seed=seed))
    out["n"] = n
    return out
