"""Word-level tokenizer.

Uses the same conventions as ``nltk.tokenize.word_tokenize`` (a Treebank-style
word tokenizer) but is implemented with plain regexes, so it needs no external
punkt data downloads -- important for offline/air-gapped training environments
and for guaranteeing identical tokenization at training and serving time.
"""

from __future__ import annotations

import re

# Word characters (possibly with one internal clitic apostrophe: "don't",
# "they're") or a single non-word, non-space character (punctuation).
_TOKEN_RE = re.compile(r"\w+(?:[’']\w+)?|[^\w\s]")

# Treebank-style clitic splits: "don't" -> ("do", "n't"); "they're" ->
# ("they", "'re"); "can't" -> ("ca", "n't"); "won't" -> ("wo", "n't").
_CLITIC_RE = re.compile(
    r"""^(?P<stem>\w+?)(?P<clitic>n[’']t|[’'](?:s|re|ve|m|ll|d))$""",
    re.IGNORECASE,
)


class Tokenizer:
    """Deterministic lowercase-preserving word tokenizer."""

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for tok in _TOKEN_RE.findall(text):
            m = _CLITIC_RE.match(tok)
            if m and len(m.group("stem")) >= 1:
                out.append(m.group("stem"))
                out.append(m.group("clitic").replace("’", "'"))
            else:
                out.append(tok)
        return out

    def tokenize_lower(self, text: str) -> list[str]:
        return self.tokenize(text.lower())


_default: Tokenizer | None = None


def get_tokenizer() -> Tokenizer:
    global _default
    if _default is None:
        _default = Tokenizer()
    return _default


def tokenize(text: str) -> list[str]:
    """Convenience wrapper: lowercase + tokenize, as the tutorial does."""
    return get_tokenizer().tokenize_lower(text)
