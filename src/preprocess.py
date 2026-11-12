"""Text preprocessing.

Two different pipelines, on purpose:

1. **Lexical (TF-IDF)**: lowercase, unescape HTML, tokenize with a
   programming-aware regex (keeps `c#`, `c++`, `node.js`, `__init__`,
   `getElementById`), drop English stop words. Bag-of-words models need this
   normalisation because they can only match identical tokens.

2. **Neural (sentence embeddings)**: only light cleaning (HTML entities,
   whitespace). Transformer models have their own sub-word tokenizer and were
   trained on natural, cased text with stop words, so aggressive cleaning
   usually *hurts* them.

The dataset has no tag column, so we also *infer* the programming language
(java / javascript / python) from keywords - see `infer_language`.
"""
from __future__ import annotations

import html
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WS = re.compile(r"\s+")
_APOS = re.compile(r"['’]")
# a token = letters/digits/underscore, optionally joined by . # + (c#, c++, node.js, os.path)
_TOKEN = re.compile(r"[a-z0-9_]+(?:[.#+][a-z0-9_#+]+)*[#+]*")
# Keep a few short words that are stop words in English but meaningful here.
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - {"not", "no", "none", "find", "get", "call"}


def clean_text(text: str) -> str:
    """Light cleaning shared by both pipelines (used as-is for embeddings)."""
    text = html.unescape(str(text))
    return _WS.sub(" ", text).strip()


def tokenize(text: str, remove_stop_words: bool = True) -> list[str]:
    """Programming-aware tokenizer for the lexical pipeline."""
    text = _APOS.sub("", clean_text(text).lower())     # doesn't -> doesnt, user's -> users
    tokens = []
    for t in _TOKEN.findall(text):
        t = t.strip(".")
        tokens.append(t)
        # dotted identifiers: keep the full form AND its parts, so that
        # "arraylist.removeall" still matches "arraylist" and "removeall"
        if "." in t:
            tokens.extend(p for p in t.split(".") if p)
    if remove_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    # drop empty and single-letter tokens ("a", "s", "x"); keep digits like "2" / "3"
    return [t for t in tokens if t and not (len(t) == 1 and t.isalpha())]


# --------------------------------------------------------------------------
# Language (tag) inference
# --------------------------------------------------------------------------
# Keyword lexicons. Each match adds a vote; the strongest language wins.
LANGUAGE_KEYWORDS = {
    "java": {
        "java", "jvm", "jdk", "jre", "spring", "hibernate", "maven", "gradle",
        "tomcat", "servlet", "jsp", "junit", "swing", "javafx", "jpa", "jdbc",
        "android", "eclipse", "intellij", "arraylist", "hashmap", "jar", "awt",
        "bean", "struts", "log4j", "jackson", "nullpointerexception", "jframe",
        "classnotfoundexception", "stringbuilder", "kotlin", "springboot",
    },
    "javascript": {
        "javascript", "js", "jquery", "node", "node.js", "nodejs", "npm",
        "angular", "angularjs", "react", "reactjs", "vue", "typescript", "dom",
        "ajax", "html", "css", "onclick", "settimeout", "document", "window",
        "express", "webpack", "json", "ecmascript", "es6", "d3", "backbone",
        "ember", "chrome", "firefox", "div", "iframe", "addeventlistener",
        "getelementbyid", "innerhtml", "browser", "undefined", "promise",
    },
    "python": {
        "python", "python3", "python2", "django", "flask", "pandas", "numpy",
        "scipy", "matplotlib", "pip", "virtualenv", "dataframe", "tkinter",
        "pygame", "sqlalchemy", "dict", "tuple", "pyqt", "py", "ipython",
        "jupyter", "anaconda", "conda", "scrapy", "sklearn", "tensorflow",
        "keras", "pytorch", "__init__", "self", "decorator", "comprehension",
        "unicode", "beautifulsoup", "selenium", "pyspark", "cython", "itertools",
    },
}


def language_votes(text: str) -> Counter:
    votes: Counter = Counter()
    for tok in tokenize(text, remove_stop_words=False):
        for lang, kws in LANGUAGE_KEYWORDS.items():
            # also match the head of dotted tokens: "os.path" -> "os", "node.js" -> "node"
            if tok in kws or tok.split(".")[0] in kws:
                votes[lang] += 1
    return votes


def infer_language(text: str) -> str:
    votes = language_votes(text)
    if not votes:
        return "unknown"
    (top, n1), *rest = votes.most_common(2) + [(None, 0)]
    return top if n1 > rest[0][1] else "unknown"


def infer_query_languages(pairs: pd.DataFrame) -> pd.Series:
    """Language of each *query*, voting over the query and all its candidates.

    Candidates of a query come from the same Stack Overflow community, so
    pooling their votes is much more reliable than looking at one short title.
    Returns a Series indexed by qid.
    """
    out = {}
    for qid, grp in pairs.groupby("qid", sort=False):
        votes = language_votes(grp["query"].iloc[0])
        votes.update({k: 2 * v for k, v in votes.items()})        # query counts 3x
        for cand in grp["candidate"]:
            votes.update(language_votes(cand))
        if not votes:
            out[qid] = "unknown"
            continue
        (top, n1), *rest = votes.most_common(2) + [(None, 0)]
        out[qid] = top if n1 > rest[0][1] else "unknown"
    return pd.Series(out, name="language")


if __name__ == "__main__":
    for s in ["How do I convert a String to an int in Java?",
              "jQuery: $(document).ready() not firing in IE8",
              "Python: os.path.join with __init__.py and C# / C++ interop"]:
        print(s, "->", tokenize(s), infer_language(s))
