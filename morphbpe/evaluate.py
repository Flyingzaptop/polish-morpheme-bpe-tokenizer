"""Tokenizer-level metrics on held-out text: fertility, compression, bits per byte, round trip.

- ``tokens_per_word``: tokens / whitespace-separated words (fertility).
- ``bytes_per_token``: UTF-8 bytes of the original text / tokens.
- ``unigram_bits_per_byte``: cross-entropy of the eval tokens under an add-one unigram model fit
  on separate text, divided by the eval bytes. A model-free compression estimate that can be
  compared across vocabularies, because it is normalised by bytes, not tokens.
- :func:`lm_bits_per_byte`: the same normalisation for a language model trained on top of the
  tokenizer: summed next-token loss (nats) / (ln 2 * bytes).
- ``roundtrip_fail``: documents where ``decode(encode(mark(x))) != x``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders

from morphbpe.morph import MorphMarker

WORDS = re.compile(r"\S+")

PROBES = [
    "Najpiękniejsze kwiaty rosną w ogrodzie babci.",
    "Przyjechaliśmy do Krakowa późnym wieczorem.",
    "Zrobiłbyś mi herbatę z cytryną?",
    "nieprzewidywalność pogody nad morzem",
    "Kupiłam dwa kilogramy jabłek za 12,50 zł.",
]
"""Short neutral phrases whose tokens are listed in the report."""


class MorphBPE:
    """A trained tokenizer plus its marker: ``encode`` marks the text first, ``decode`` is plain."""

    def __init__(self, tok: Tokenizer, marker: MorphMarker | None = None) -> None:
        self.tok = tok
        self.marker = marker or MorphMarker()

    @classmethod
    def load(cls, directory: Path) -> MorphBPE:
        return cls(Tokenizer.from_file(str(directory / "tokenizer.json")))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(self.marker.mark(text), add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        encs = self.tok.encode_batch([self.marker.mark(t) for t in texts], add_special_tokens=False)
        return [e.ids for e in encs]

    def tokens(self, text: str) -> list[str]:
        """Readable token strings of ``text``."""
        enc = self.tok.encode(self.marker.mark(text), add_special_tokens=False)
        return [readable(t) for t in enc.tokens]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)


def read_texts(path: Path, field: str = "text") -> list[str]:
    """Documents of an eval file: ``.jsonl`` -> ``record[field]`` per line, else one per line."""
    with path.open(encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh if line.strip()]
    if path.suffix == ".jsonl":
        return [str(json.loads(line)[field]) for line in lines]
    return lines


def unigram_counts(mtok: MorphBPE, texts: Sequence[str]) -> Counter[int]:
    """Token counts of ``texts`` (the fit side of the unigram estimate)."""
    counts: Counter[int] = Counter()
    for ids in mtok.encode_batch(texts):
        counts.update(ids)
    return counts


def unigram_bits(ids: Sequence[Sequence[int]], counts: Counter[int], vocab: int) -> float:
    """Total bits of ``ids`` under ``p(t) = (count(t) + 1) / (N + V)``."""
    total = sum(counts.values()) + vocab
    return -sum(math.log2((counts.get(t, 0) + 1) / total) for doc in ids for t in doc)


def lm_bits_per_byte(total_nll_nats: float, n_bytes: int) -> float:
    """Bits per byte from a language model's summed next-token loss over a text of ``n_bytes``."""
    if n_bytes <= 0:
        raise ValueError("need a positive byte count")
    return total_nll_nats / (math.log(2) * n_bytes)


def evaluate_texts(
    mtok: MorphBPE, texts: Sequence[str], counts: Counter[int] | None = None
) -> dict[str, Any]:
    """Metrics for one set of documents; ``counts`` enables the unigram bits-per-byte estimate."""
    ids = mtok.encode_batch(texts)
    tokens = sum(len(x) for x in ids)
    words = sum(len(WORDS.findall(t)) for t in texts)
    size = sum(len(t.encode("utf-8")) for t in texts)
    decoded = mtok.tok.decode_batch(ids, skip_special_tokens=False)
    bad = sum(d != t for d, t in zip(decoded, texts))
    out: dict[str, Any] = {
        "docs": len(texts),
        "tokens": tokens,
        "words": words,
        "bytes": size,
        "tokens_per_word": round(tokens / max(words, 1), 4),
        "bytes_per_token": round(size / max(tokens, 1), 4),
        "roundtrip_fail": bad,
    }
    if counts is not None and size > 0:
        vocab = mtok.tok.get_vocab_size(with_added_tokens=True)
        out["unigram_bits_per_byte"] = round(unigram_bits(ids, counts, vocab) / size, 4)
    return out


def evaluate(
    mtok: MorphBPE, sets: dict[str, Path], fit: Sequence[Path] = (), probes: Sequence[str] = PROBES
) -> dict[str, Any]:
    """Metrics for every named eval file, plus the tokens of each probe phrase."""
    counts = None
    if fit:
        counts = unigram_counts(mtok, [t for p in fit for t in read_texts(p)])
    report: dict[str, Any] = {name: evaluate_texts(mtok, read_texts(p), counts) for name, p in sets.items()}
    report["probes"] = {p: mtok.tokens(p) for p in probes}
    return report


def readable(token: str) -> str:
    """Byte-level symbols back to text for display (e.g. the space symbol -> a real space)."""
    return str(decoders.ByteLevel().decode([token]))
