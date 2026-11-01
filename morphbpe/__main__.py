"""Command line: mark a corpus, train BPE on it, evaluate, show segmentations.

    python -m morphbpe mark     --input corpus/ --output marked/ --workers 8
    python -m morphbpe train    --input marked/ --output tok/ --vocab 32768
    python -m morphbpe truncate --tokenizer tok/ --output tok-16k/ --vocab 16384
    python -m morphbpe eval     --tokenizer tok/ --eval heldout.txt other.jsonl [--fit fit.txt]
    python -m morphbpe show     --tokenizer tok/ "Przyjechaliśmy do Krakowa."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from morphbpe.spec import DEFAULT_VOCAB, SPECIAL_TOKENS


def text_files(path: Path) -> list[Path]:
    """A single file, or the sorted ``*.txt`` files of a directory."""
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(path.glob("*.txt"))
        if files:
            return files
    raise SystemExit(f"{path}: no .txt files")


def cmd_mark(a: argparse.Namespace) -> None:
    from morphbpe.train import mark_files

    print(json.dumps(mark_files(text_files(a.input), a.output, a.workers)))


def cmd_train(a: argparse.Namespace) -> None:
    from morphbpe.train import save, timed, train_bpe

    files = text_files(a.input)
    special = [*SPECIAL_TOKENS, *a.special]
    tok, secs = timed(train_bpe, files, a.vocab, special, a.min_frequency)
    meta = {
        "kind": "morph-bpe",
        "vocab": a.vocab,
        "special": special,
        "min_frequency": a.min_frequency,
        "train_files": len(files),
        "train_seconds": secs,
    }
    print(json.dumps(save(tok, a.output, meta, allow_smaller=a.allow_smaller), indent=1))


def cmd_truncate(a: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    from morphbpe.train import save, truncate_bpe

    src = a.tokenizer / "tokenizer.json"
    meta_path = a.tokenizer / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    tok = truncate_bpe(Tokenizer.from_file(str(src)), a.vocab)
    meta = {**meta, "vocab": a.vocab, "truncated_from": str(a.tokenizer)}
    meta.pop("sha256", None)
    print(json.dumps(save(tok, a.output, meta), indent=1))


def cmd_eval(a: argparse.Namespace) -> None:
    from morphbpe.evaluate import MorphBPE, evaluate

    sets = {p.stem: p for p in a.eval}
    if len(sets) != len(a.eval):
        raise SystemExit("--eval files need distinct names")
    report = evaluate(MorphBPE.load(a.tokenizer), sets, fit=a.fit)
    print(json.dumps(report, indent=1, ensure_ascii=False))


def cmd_show(a: argparse.Namespace) -> None:
    from morphbpe.evaluate import MorphBPE

    mtok = MorphBPE.load(a.tokenizer)
    for text in a.text:
        print(" | ".join(mtok.tokens(text)))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m morphbpe", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("mark", help="insert morph boundaries (Morfeusz 2) into raw text files")
    p.add_argument("--input", type=Path, required=True, help="a .txt file or a directory of them")
    p.add_argument("--output", type=Path, required=True, help="directory for the marked files")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_mark)

    p = sub.add_parser("train", help="train byte-level BPE on marked files")
    p.add_argument("--input", type=Path, required=True, help="marked .txt file or directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--special", nargs="*", default=[], help="extra added tokens")
    p.add_argument("--allow-smaller", action="store_true", help="accept a smaller vocab (tiny corpora)")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("truncate", help="smaller vocabulary = prefix of the merge list")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vocab", type=int, required=True)
    p.set_defaults(fn=cmd_truncate)

    p = sub.add_parser("eval", help="fertility, bytes per token, bits per byte, round trip")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--eval", type=Path, nargs="+", required=True, help="raw (unmarked) text files")
    p.add_argument("--fit", type=Path, nargs="*", default=[], help="raw text for the unigram fit")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("show", help="print the tokens of some text")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("text", nargs="+")
    p.set_defaults(fn=cmd_show)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
