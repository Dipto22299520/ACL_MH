"""Bangla text normalisation for BanglaT5 input and for scoring.

BanglaT5 was pretrained on text passed through csebuetnlp/normalizer. If that package is
installed (`pip install git+https://github.com/csebuetnlp/normalizer`) it is used. If not,
a small built-in fallback does the parts that matter most for the tokenizer: Unicode NFKC,
no zero-width characters, and single spaces.
NFKC writes the nukta letters (ড় ঢ় য়) as base + nukta, which is the form the BanglaT5
vocabulary uses (checked 2026-11-08: 2,788 vocab pieces with য+nukta, 0 with precomposed য়).
Which normaliser ran is recorded with every result (NORMALIZER).
"""
import re
import unicodedata

try:
    from normalizer import normalize as _official  # csebuetnlp

    NORMALIZER = "csebuetnlp/normalizer"
except ImportError:
    _official = None
    NORMALIZER = "builtin-fallback (NFKC)"

_ZW = re.compile("[​‌‍⁠﻿]")
_WS = re.compile(r"\s+")


def _fallback(text):
    t = unicodedata.normalize("NFKC", text)
    t = _ZW.sub("", t)
    return _WS.sub(" ", t).strip()


def normalize(text):
    text = text or ""
    if _official is not None:
        return _WS.sub(" ", _official(text)).strip()
    return _fallback(text)
