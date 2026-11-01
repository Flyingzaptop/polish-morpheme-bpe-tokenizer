"""Morfeusz 2 segmentation of Polish words into stem | ending (+ agglutinates).

Only boundaries are inserted (``MORPH_MARK``); the text itself never changes, so
``decode(encode(mark(x))) == x``. Unknown words (Morfeusz tag ``ign``: names, abbreviations,
typos) and suppletive forms are left whole and handled by BPE alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from morphbpe.spec import MORPH_MARK

WORD = re.compile(r"[^\W\d_]{4,}")
"""Letter-only runs of 4+ characters are analysed; shorter words stay whole."""

MAX_ENDING = 5  # longer "endings" are derivation or suppletion, not inflection
MIN_STEM = 2
CACHE_LIMIT = 2_000_000

Analysis = tuple[int, int, tuple[Any, ...]]
"""One Morfeusz edge: (start node, end node, (orth, lemma, tag, names, qualifiers))."""


def common_prefix(a: str, b: str) -> int:
    """Length of the case-insensitive common prefix of ``a`` and ``b``."""
    n = 0
    for x, y in zip(a.casefold(), b.casefold()):
        if x != y:
            break
        n += 1
    return n


def stem_split(orth: str, lemmas: Iterable[str]) -> list[str]:
    """Split one segment at the longest prefix it shares with any of its lemmas.

    No split when the stem would be shorter than ``MIN_STEM``, when the whole segment equals the
    shared prefix, or when the remaining ending is longer than ``MAX_ENDING``.
    """
    best = max((common_prefix(orth, lemma) for lemma in lemmas), default=0)
    if best < MIN_STEM or best >= len(orth) or len(orth) - best > MAX_ENDING:
        return [orth]
    return [orth[:best], orth[best:]]


def segments(word: str, analyses: Sequence[Analysis]) -> list[str]:
    """Morph pieces of ``word`` from Morfeusz ``analyse`` output (a DAG of segments).

    Walks the DAG from node 0, always taking the longest edge (fewest segments: the whole word
    when Morfeusz allows it), and splits every segment into stem | ending. Falls back to the
    whole word when the DAG has gaps or the pieces do not spell ``word`` exactly.
    """
    nodes: dict[int, dict[int, tuple[str, list[str]]]] = {}
    for start, end, (orth, lemma, tag, *_rest) in analyses:
        if tag == "ign":
            continue
        entry = nodes.setdefault(start, {}).setdefault(end, (orth, []))
        entry[1].append(lemma.split(":", 1)[0])  # "by:T" -> "by"
    if not nodes:
        return [word]
    last = max(end for edges in nodes.values() for end in edges)
    pieces: list[str] = []
    node = 0
    while node != last:
        edges = nodes.get(node)
        if not edges:
            return [word]
        end = max(edges)
        orth, lemmas = edges[end]
        pieces.extend(stem_split(orth, lemmas))
        node = end
    return pieces if "".join(pieces) == word else [word]


class MorphMarker:
    """Inserts ``MORPH_MARK`` at morph boundaries. Create one per process (not picklable)."""

    def __init__(self) -> None:
        import morfeusz2

        self._morf = morfeusz2.Morfeusz(generate=False, expand_tags=False)
        self._cache: dict[str, str] = {}

    def word(self, word: str) -> str:
        """``word`` with marks between its morph pieces (cached)."""
        marked = self._cache.get(word)
        if marked is None:
            marked = MORPH_MARK.join(segments(word, self._morf.analyse(word)))
            if len(self._cache) >= CACHE_LIMIT:
                self._cache.clear()
            self._cache[word] = marked
        return marked

    def mark(self, text: str) -> str:
        """Mark every analysable word of ``text``; everything else is copied unchanged."""
        return WORD.sub(lambda m: self.word(m.group(0)), text)


def unmark(text: str) -> str:
    """Remove all boundary marks."""
    return text.replace(MORPH_MARK, "")
