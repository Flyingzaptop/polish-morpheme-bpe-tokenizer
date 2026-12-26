"""Checks for the segmentation rules, the lossless pipeline and the metrics.

    python -m unittest discover -s tests
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morphbpe.evaluate import lm_bits_per_byte, unigram_bits  # noqa: E402
from morphbpe.morph import segments, stem_split  # noqa: E402
from morphbpe.spec import MORPH_MARK  # noqa: E402

HAS_MORFEUSZ = importlib.util.find_spec("morfeusz2") is not None


class SegmentRules(unittest.TestCase):
    """Pure functions, fed with hand-written analyses in Morfeusz's output format."""

    def test_stem_split(self) -> None:
        self.assertEqual(stem_split("kwiatami", ["kwiat"]), ["kwiat", "ami"])
        self.assertEqual(stem_split("kwiat", ["kwiat"]), ["kwiat"])  # nothing left to split off
        self.assertEqual(stem_split("ludzie", ["człowiek"]), ["ludzie"])  # suppletive form
        self.assertEqual(stem_split("piękniejszymi", ["piękny"]), ["piękniejszymi"])  # long ending

    def test_segments_dag(self) -> None:
        analyses = [
            (0, 1, ("przyjechali", "przyjechać", "praet:pl:m1:perf", [], [])),
            (1, 2, ("śmy", "być", "aglt:pl:pri:imperf:nwok", [], [])),
        ]
        self.assertEqual(segments("przyjechaliśmy", analyses), ["przyjecha", "li", "śmy"])

    def test_unknown_word_stays_whole(self) -> None:
        self.assertEqual(segments("xqzt", [(0, 1, ("xqzt", "xqzt", "ign", [], []))]), ["xqzt"])

    def test_pieces_must_spell_word(self) -> None:
        bad = [(0, 1, ("abcd", "abc", "subst:sg:nom:m3", [], []))]
        self.assertEqual(segments("abce", bad), ["abce"])


class Metrics(unittest.TestCase):
    def test_bits(self) -> None:
        self.assertAlmostEqual(lm_bits_per_byte(8 * 0.6931471805599453, 8), 1.0)
        # two equally likely tokens out of a vocab of 2 -> 1 bit each
        self.assertAlmostEqual(unigram_bits([[0, 1]], Counter({0: 1, 1: 1}), 2), 2.0)


@unittest.skipUnless(HAS_MORFEUSZ, "morfeusz2 not installed")
class Pipeline(unittest.TestCase):
    def test_mark_train_roundtrip(self) -> None:
        from morphbpe.evaluate import MorphBPE, evaluate_texts, read_texts
        from morphbpe.morph import MorphMarker, unmark
        from morphbpe.train import save, train_bpe

        marker = MorphMarker()
        text = "Przyjechaliśmy do Krakowa i zrobiłbyś herbatę."
        marked = marker.mark(text)
        self.assertIn(MORPH_MARK, marked)
        self.assertEqual(unmark(marked), text)

        sample = read_texts(ROOT / "examples" / "sample_pl.txt")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "marked.txt"
            src.write_text("".join(marker.mark(t) + "\n" for t in sample), encoding="utf-8")
            tok = train_bpe([src], vocab=400, min_frequency=2)
            save(tok, Path(tmp) / "tok", {"vocab": 400}, allow_smaller=True)
            mtok = MorphBPE(tok, marker)
            held = read_texts(ROOT / "examples" / "heldout_pl.txt")
            report = evaluate_texts(mtok, held, Counter(t for ids in mtok.encode_batch(sample) for t in ids))
            self.assertEqual(report["roundtrip_fail"], 0)
            self.assertGreater(report["tokens_per_word"], 1.0)
            self.assertGreater(report["unigram_bits_per_byte"], 0.0)
            vocab = tok.get_vocab()
            self.assertFalse(any(MORPH_MARK in t for t in vocab))


if __name__ == "__main__":
    unittest.main()
