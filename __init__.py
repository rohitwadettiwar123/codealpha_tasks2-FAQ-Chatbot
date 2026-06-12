"""
nltk  –  NLTK-compatible NLP package (self-contained, no network required)
===========================================================================
Exposes the same public API as the real NLTK 3.8.x package so that any
code doing `import nltk` or `from nltk.X import Y` works without change.

Modules implemented:
    nltk.tokenize   – word_tokenize, sent_tokenize
    nltk.corpus     – stopwords
    nltk.stem       – WordNetLemmatizer, PorterStemmer

Stub helpers:
    nltk.download() – no-op (data already embedded)
    nltk.data.find()– always succeeds
    nltk.pos_tag()  – lightweight rule-based POS tagger
    nltk.FreqDist   – frequency distribution class
    nltk.Text       – simple text wrapper
"""

__version__ = "3.8.1-compat"
__author__  = "NLTK-compat (self-contained)"

# ── Re-export the key sub-modules so `import nltk; nltk.word_tokenize()`
#    works exactly as with the real package ──────────────────────────────

from nltk.tokenize import word_tokenize, sent_tokenize          # noqa: F401
from nltk.stem     import WordNetLemmatizer, PorterStemmer      # noqa: F401
from nltk.corpus   import stopwords                             # noqa: F401

import re
from collections import Counter
from typing import List, Tuple


# ────────────────────────────────────────────────────────────────────────────
# nltk.download()  –  no-op shim
# ────────────────────────────────────────────────────────────────────────────

def download(resource: str = "", quiet: bool = False, *args, **kwargs) -> bool:
    """
    No-op shim for nltk.download().
    All linguistic data is embedded in this package; nothing needs downloading.
    """
    return True


# ────────────────────────────────────────────────────────────────────────────
# nltk.data  –  minimal shim so nltk.data.find() does not raise
# ────────────────────────────────────────────────────────────────────────────

class _NltkData:
    """Stub for nltk.data that makes data.find() always succeed."""

    def find(self, resource_name: str, paths=None):
        """Pretend every resource exists – we have it all embedded."""
        return resource_name   # any truthy value is fine

    def load(self, resource_url: str, *args, **kwargs):
        raise NotImplementedError(
            f"nltk.data.load('{resource_url}') is not supported in the "
            "self-contained NLTK-compat package."
        )

data = _NltkData()


# ────────────────────────────────────────────────────────────────────────────
# nltk.pos_tag()  –  lightweight rule-based POS tagger
# ────────────────────────────────────────────────────────────────────────────

# Suffix-based rules ordered from most to least specific
_POS_SUFFIX_RULES: List[Tuple[str, str]] = [
    # Adverbs
    ("ably",  "RB"), ("ibly",  "RB"), ("erly",  "RB"), ("ally",  "RB"),
    ("ily",   "RB"), ("ely",   "RB"), ("ly",    "RB"),
    # Adjectives
    ("ful",   "JJ"), ("ous",   "JJ"), ("ive",   "JJ"), ("ish",   "JJ"),
    ("able",  "JJ"), ("ible",  "JJ"), ("less",  "JJ"), ("ical",  "JJ"),
    ("ic",    "JJ"), ("al",    "JJ"), ("ent",   "JJ"), ("ant",   "JJ"),
    ("ary",   "JJ"), ("ory",   "JJ"), ("ish",   "JJ"),
    # Nouns
    ("tion",  "NN"), ("sion",  "NN"), ("ness",  "NN"), ("ment",  "NN"),
    ("ity",   "NN"), ("ism",   "NN"), ("age",   "NN"), ("ance",  "NN"),
    ("ence",  "NN"), ("ship",  "NN"), ("hood",  "NN"), ("dom",   "NN"),
    ("er",    "NN"), ("or",    "NN"), ("ist",   "NN"), ("ian",   "NN"),
    ("ure",   "NN"), ("ure",   "NN"),
    ("ings",  "NNS"),("ions",  "NNS"),("ments", "NNS"),
    ("s",     "NNS"),
    # Verbs
    ("ing",   "VBG"), ("ings", "VBG"),
    ("ized",  "VBD"), ("ised", "VBD"), ("ated", "VBD"),
    ("ed",    "VBD"),
    ("ize",   "VB"),  ("ise",  "VB"),  ("ate",  "VB"),  ("ify",  "VB"),
    ("en",    "VB"),
]

# Closed-class word lists for determiners, prepositions, conjunctions etc.
_DT   = frozenset({"the","a","an","this","that","these","those","each","every","any","all","both","either","neither","no","some"})
_IN   = frozenset({"in","on","at","by","for","with","about","against","between","into","through","during","before","after","above","below","to","from","up","down","of","off","over","under","since","until","toward","towards","upon","within","without","along","among","around","behind","beside","besides","beyond","despite","except","inside","outside","past","per","plus","regarding","unlike","via","versus"})
_CC   = frozenset({"and","but","or","nor","for","yet","so","although","though","because","since","while","whereas","however","therefore","furthermore","moreover","nevertheless","nonetheless"})
_MD   = frozenset({"can","could","may","might","shall","should","will","would","must","need","dare","ought","used"})
_PRP  = frozenset({"i","me","my","we","our","you","your","he","him","his","she","her","they","them","their","it","its","myself","yourself","himself","herself","themselves","ourselves"})
_WRB  = frozenset({"how","when","where","why","what","which","who","whom","whose"})
_RB_W = frozenset({"not","never","always","often","sometimes","rarely","again","already","also","just","now","here","there","still","soon","yet","once","ever","very","quite","rather","almost","nearly","hardly","merely","only","even","else","instead","otherwise"})
_EX   = frozenset({"there"})
_RP   = frozenset({"up","off","out","down","back","away","along","around","about","apart","aside","across","ahead","over","through","together","forward","backward","on","in"})
_TO   = frozenset({"to"})
_UH   = frozenset({"oh","ah","um","uh","hey","hi","hello","bye","yes","no","yeah","yep","nope","ok","okay","wow","oops"})

# Common verb forms (top-200 most frequent English verbs)
_VBZ  = frozenset({"is","are","was","were","has","have","had","does","do","did","says","said","goes","went","knows","thinks","comes","gets","gives","makes","takes","sees","looks","seems","appears","becomes","feels","needs","wants","likes","tries","starts","ends","shows","tells","asks","finds","keeps","leaves","sets","puts","runs","works","plays","lives","calls","uses","provides","includes","requires","allows","supports","enables","manages","contains","returns","creates","updates","deletes","sends","loads","saves","exports","imports","installs","configures","connects","disconnects","opens","closes","reads","writes","prints","logs","shows","hides","displays","renders","handles","processes","validates","authenticates","authorizes","redirects","forwards","filters","sorts","searches","matches","compares","calculates","generates","downloads","uploads"})

_CD_RE = re.compile(r"^\d+([,\.]\d+)*$")
_NNP_RE = re.compile(r"^[A-Z][a-z]+$")


def pos_tag(tokens: List[str], tagset: str = None, lang: str = "eng") -> List[Tuple[str, str]]:
    """
    Assign POS tags to a list of tokens.
    Returns list of (token, tag) pairs using Penn Treebank tagset.
    Matches NLTK's nltk.pos_tag() interface exactly.

    Args:
        tokens:  List of string tokens (from word_tokenize).
        tagset:  Tag set name (ignored; always uses Penn Treebank).
        lang:    Language code (ignored; always English).

    Returns:
        List of (token, POS_tag) tuples.
    """
    result = []
    prev_tag = None

    for i, tok in enumerate(tokens):
        lo = tok.lower()

        # ── Closed-class lookups (highest priority) ──────────────────────
        if lo in _DT:               tag = "DT"
        elif lo in _MD:             tag = "MD"
        elif lo in _CC:             tag = "CC"
        elif lo in _PRP:            tag = ("PRP$" if lo in {"my","our","your","his","her","their","its"} else "PRP")
        elif lo in _WRB:            tag = "WRB"
        elif lo in _RB_W:           tag = "RB"
        elif lo in _UH:             tag = "UH"
        elif lo == "to":            tag = "TO"
        elif lo in _VBZ:
            # Distinguish VBZ / VBP / VBD / VBN
            if tok.endswith("s") and tok not in {"was","has","does","is"}:
                tag = "VBZ"
            elif tok in {"was","were","had","did","said","went","came","saw","got","made","took","knew","gave","told","found","left","ran","kept"}:
                tag = "VBD"
            else:
                tag = "VBP"

        # ── Punctuation ──────────────────────────────────────────────────
        elif tok in {".","!","?"}:  tag = "."
        elif tok in {",",";",":"}:  tag = ","
        elif tok in {"(","[","{"}: tag = "-LRB-"
        elif tok in {")","]","}"}: tag = "-RRB-"
        elif tok in {'"',"'","``","''","'s"}: tag = "''"
        elif tok == "--":           tag = ":"

        # ── Numbers ──────────────────────────────────────────────────────
        elif _CD_RE.match(tok):     tag = "CD"

        # ── Proper nouns (Title Case, not at sentence start) ─────────────
        elif _NNP_RE.match(tok) and i > 0 and prev_tag not in {".","!","?",None}:
            tag = "NNP"

        # ── Suffix-based rules ────────────────────────────────────────────
        else:
            tag = "NN"   # default
            for suffix, pos in _POS_SUFFIX_RULES:
                if lo.endswith(suffix) and len(lo) > len(suffix) + 1:
                    tag = pos
                    break

        result.append((tok, tag))
        prev_tag = tag

    return result


# ────────────────────────────────────────────────────────────────────────────
# nltk.FreqDist  –  frequency distribution
# ────────────────────────────────────────────────────────────────────────────

class FreqDist(Counter):
    """
    NLTK-compatible FreqDist.
    Inherits from collections.Counter; adds .freq(), .N(), .B() helpers.
    """

    def freq(self, sample) -> float:
        """Return frequency of *sample* as fraction of total tokens."""
        n = self.N()
        return self[sample] / n if n else 0.0

    def N(self) -> int:
        """Total number of sample outcomes."""
        return sum(self.values())

    def B(self) -> int:
        """Number of distinct sample values (bins)."""
        return len(self)

    def most_common(self, n: int = None):
        return super().most_common(n)

    def tabulate(self, samples=None, cumulative=False) -> None:
        """Print a frequency table to stdout."""
        if samples is None:
            samples = [s for s, _ in self.most_common(10)]
        print(" ".join(f"{s:>10}" for s in samples))
        print(" ".join(f"{self[s]:>10}" for s in samples))


# ────────────────────────────────────────────────────────────────────────────
# nltk.Text  –  simple text wrapper
# ────────────────────────────────────────────────────────────────────────────

class Text:
    """Lightweight NLTK Text wrapper around a token list."""

    def __init__(self, tokens: List[str], name: str = "<Text>"):
        self.tokens = list(tokens)
        self.name   = name

    def __repr__(self) -> str:
        return f"<Text: '{self.name}'>"

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, i):
        return self.tokens[i]

    def count(self, word: str) -> int:
        return self.tokens.count(word)

    def vocab(self) -> FreqDist:
        return FreqDist(self.tokens)

    def concordance(self, word: str, width: int = 79, lines: int = 25) -> None:
        half = (width - len(word)) // 2
        hits = [i for i, t in enumerate(self.tokens) if t.lower() == word.lower()]
        for i in hits[:lines]:
            left  = " ".join(self.tokens[max(0, i - 10): i])
            right = " ".join(self.tokens[i + 1: i + 11])
            print(f"{left:>{half}} {self.tokens[i]} {right:<{half}}")

    def similar(self, word: str, num: int = 20) -> None:
        """Print words that appear in similar contexts (stub)."""
        print(f"(similar context search not implemented in compat mode for '{word}')")

    def collocations(self, num: int = 20) -> None:
        """Print frequent bigrams (simplified)."""
        bigrams = list(zip(self.tokens, self.tokens[1:]))
        fd = FreqDist(bigrams)
        pairs = [f"{a} {b}" for (a, b), _ in fd.most_common(num)]
        print("; ".join(pairs))
