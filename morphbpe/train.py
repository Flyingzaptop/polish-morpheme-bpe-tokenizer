"""Mark a corpus and train byte-level BPE on the marked text with HF ``tokenizers``.

Pipeline: no normalizer; pre-tokenizer = split on ``MORPH_MARK`` (mark removed) -> split on
``WORD_REGEX`` (pieces kept) -> byte-level symbols. BPE merges therefore never cross a morph
boundary, and the trained tokenizer decodes marked input back to the unmarked text.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from morphbpe.spec import MORPH_MARK, SPECIAL_TOKENS, WORD_REGEX

BYTE_ALPHABET = pre_tokenizers.ByteLevel.alphabet()
T = TypeVar("T")


def pre_tokenizer(regex: str = WORD_REGEX) -> pre_tokenizers.PreTokenizer:
    """Split on the morph mark (removed), then on ``regex`` (isolated), then map to bytes."""
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(MORPH_MARK, behavior="removed"),
            pre_tokenizers.Split(Regex(regex), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def empty_tokenizer(regex: str = WORD_REGEX) -> Tokenizer:
    """An untrained BPE tokenizer with the morph-aware pre-tokenizer and a byte-level decoder."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizer(regex)
    tok.decoder = decoders.ByteLevel()
    return tok


def train_bpe(
    files: Sequence[Path],
    vocab: int,
    special: Sequence[str] = SPECIAL_TOKENS,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train BPE on already-marked text files (see :func:`mark_files`)."""
    if not files:
        raise ValueError("no training files")
    tok = empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=list(special),
        initial_alphabet=BYTE_ALPHABET,
        min_frequency=min_frequency,
        show_progress=False,
    )
    tok.train([str(f) for f in files], trainer)
    return tok


def truncate_bpe(tok: Tokenizer, vocab: int) -> Tokenizer:
    """A smaller BPE = a prefix of the merge list (ids are assigned in merge order)."""
    data = json.loads(tok.to_str())
    model = data["model"]
    base = len(model["vocab"]) - len(model["merges"])  # added tokens + byte alphabet
    if vocab < base or vocab > len(model["vocab"]):
        raise ValueError(f"cannot truncate {len(model['vocab'])} to {vocab} (minimum {base})")
    model["vocab"] = {t: i for t, i in model["vocab"].items() if i < vocab}
    model["merges"] = model["merges"][: vocab - base]
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file in the same directory, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save(tok: Tokenizer, out: Path, meta: dict[str, Any], allow_smaller: bool = False) -> dict[str, Any]:
    """Write ``tokenizer.json`` and ``meta.json`` (with the file hash).

    The vocabulary must have exactly ``meta["vocab"]`` entries; with ``allow_smaller`` a smaller
    one (a corpus too small for the requested size) is accepted and recorded.
    """
    size = tok.get_vocab_size(with_added_tokens=True)
    want = int(meta["vocab"])
    if size > want or (size < want and not allow_smaller):
        raise ValueError(f"vocab {size} != requested {want}")
    text = tok.to_str(pretty=True)
    atomic_write_text(out / "tokenizer.json", text)
    meta = {
        **meta,
        "vocab_actual": size,
        "morph_mark": f"U+{ord(MORPH_MARK):04X}",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    atomic_write_text(out / "meta.json", json.dumps(meta, indent=1))
    return meta


_MARKER: Any = None


def _init_worker() -> None:
    global _MARKER
    from morphbpe.morph import MorphMarker

    _MARKER = MorphMarker()


def _mark_one(job: tuple[Path, Path]) -> str:
    src, dst = job
    if dst.exists():
        return "skipped"
    with src.open(encoding="utf-8") as fh:
        atomic_write_text(dst, "".join(_MARKER.mark(line) for line in fh))
    return "marked"


def mark_files(files: Sequence[Path], out_dir: Path, workers: int = 4) -> dict[str, int]:
    """Mark every file into ``out_dir`` (same file names); existing outputs are kept (resumable)."""
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise ValueError("input files must have distinct names")
    out_dir = out_dir.resolve()
    if any(f.resolve().parent == out_dir for f in files):
        raise ValueError("output directory must differ from the input directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(f, out_dir / f.name) for f in files]
    done: dict[str, int] = {"marked": 0, "skipped": 0}
    with ProcessPoolExecutor(max(1, workers), initializer=_init_worker) as pool:
        for status in pool.map(_mark_one, jobs, chunksize=1):
            done[status] += 1
    return done


def timed(fn: Callable[..., T], *args: Any, **kwargs: Any) -> tuple[T, float]:
    """``(fn(*args, **kwargs), seconds)``."""
    start = time.monotonic()
    return fn(*args, **kwargs), round(time.monotonic() - start, 1)
