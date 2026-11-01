"""Settings shared by marking, training and evaluation."""

from __future__ import annotations

MORPH_MARK = "\ufdd0"
"""Boundary mark between morph pieces: a Unicode noncharacter, so it never occurs in real text
(the private-use area can). The pre-tokenizer splits on it and drops it, so decoding is lossless:
``decode(encode(mark(x))) == x``."""

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]
"""Default added tokens; extend with ``--special`` on the command line."""

DEFAULT_VOCAB = 32768
"""Total vocabulary incl. special tokens and the 256 byte symbols (a multiple of 128)."""

WORD_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"| ?\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
"""Pre-tokenization pieces: case-aware letter runs (with one optional leading non-letter such as a
space), single digits (with an optional leading space, so numbers never merge into arbitrary
chunks and a number does not cost an extra space token), punctuation runs, line breaks and
whitespace."""
