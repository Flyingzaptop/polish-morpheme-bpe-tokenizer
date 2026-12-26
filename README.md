# polish-morpheme-bpe-tokenizer

A morphology-aware tokenizer for Polish. Words are first cut into morpheme-like pieces (stem,
ending, agglutinated clitics) with the Morfeusz 2 morphological analyser; byte-level BPE is then
trained on top, with merges that never cross a piece boundary. Decoding is lossless.

## The idea

Polish inflects heavily: one lemma appears in many forms that share a stem and differ in a short
ending (`kwiat`, `kwiaty`, `kwiatami`, `kwiatów`, ...), and past-tense verbs and conditionals
carry clitics glued to the end (`przyjechali-śmy`, `zrobił-by-ś`). Plain BPE learns whatever
character runs are frequent, so the same stem can be cut differently in different forms. Here
the analyser marks where the stem ends and the ending begins, and BPE only builds tokens inside
those pieces: the stem piece is tokenized on its own, whichever ending follows it.

## How it works

### 1. Marking (`morphbpe/morph.py`)

For every run of 4 or more letters:

1. **Analyse.** Morfeusz returns a DAG of segments: edges `(start, end, (orth, lemma, tag, ...))`.
   Agglutinates (`śmy`, `by`, `ś`, ...) are separate edges. Edges tagged `ign` (unknown to the
   dictionary: names, abbreviations, typos) are dropped.
2. **Walk.** From node 0, always take the longest outgoing edge, i.e. the path with the fewest
   segments; the whole word when the dictionary allows it.
3. **Stem | ending.** For each segment with orth `o` and lemmas `L`,
   `p = max over l in L of |common_prefix(casefold(o), casefold(l))|`.
   Split `o` into `o[:p] | o[p:]` when `p ≥ 2`, the ending is non-empty, and
   `|o| − p ≤ 5`; otherwise keep `o` whole. A long "ending" means derivation or suppletion, not
   inflection, and is left alone.
4. **Check.** If the walk hits a gap or the pieces do not spell the word exactly, the word stays
   whole.
5. **Mark.** Pieces are joined with `U+FDD0`, a Unicode noncharacter that does not occur in real
   text. Nothing else in the text changes.

Examples (lemma prefix rule, not a linguistic morpheme analysis):

| word | pieces |
|---|---|
| przyjechaliśmy | przyjecha · li · śmy |
| zrobiłbyś | zrobi · ł · by · ś |
| kwiatami | kwiat · ami |
| Krakowa | Krak · owa |
| książkach | książka · ch |
| najpiękniejsze | najpiękniejsze (no shared prefix with the lemma *piękny*) |

The cut is where the form stops matching its lemma, so `książkach` becomes `książka · ch`.

### 2. Training (`morphbpe/train.py`)

One HF `tokenizers` pipeline, no normalizer:

1. split on `U+FDD0` and **remove** the mark;
2. split on a regex: case-aware letter runs with one optional leading non-letter (usually the
   space), single digits with an optional leading space, punctuation runs, line breaks,
   whitespace;
3. byte-level symbols (256-symbol initial alphabet, so every input is encodable);
4. BPE with the given vocabulary size (special tokens and the byte alphabet included) and a
   minimum pair frequency.

Because the mark is removed before the model sees the text, it never becomes a token and the
byte-level decoder returns the original text: `decode(encode(mark(x))) == x` for any `x` that
does not itself contain `U+FDD0`. At inference the text must be marked the same way before
encoding; `MorphBPE` in `evaluate.py` does both steps.

A smaller vocabulary can be cut from a trained one: BPE ids follow merge order, so the first
`V − base` merges form a valid `V`-sized tokenizer (`truncate`).

### 3. Metrics (`morphbpe/evaluate.py`)

On raw (unmarked) held-out text, after marking:

- **tokens per word** (fertility): `tokens / whitespace-separated words`;
- **bytes per token**: `UTF-8 bytes of the original text / tokens`;
- **unigram bits per byte**: fit `p(t) = (count(t) + 1) / (N + V)` on separate text
  (`--fit`), then `−Σ log2 p(t) / bytes` over the eval tokens. A model-free compression estimate;
  dividing by bytes rather than tokens makes it comparable across vocabularies;
- **LM bits per byte** (`lm_bits_per_byte`): for a language model trained on this tokenizer,
  `Σ next-token loss in nats / (ln 2 · bytes)`, the same normalisation for model loss;
- **round-trip failures**: documents where decoding does not give back the original text;
- the tokens of a few neutral probe phrases.

## Code layout

```
morphbpe/
  spec.py       boundary mark, default special tokens and vocabulary size, pre-tokenizer regex
  morph.py      Morfeusz DAG walk, stem | ending rule, MorphMarker (cached), unmark
  train.py      pre-tokenizer, BPE training, truncation, save with meta + hash,
                parallel resumable corpus marking
  evaluate.py   MorphBPE (mark + encode), fertility, bytes per token, bits per byte, round trip
  __main__.py   command line: mark / train / truncate / eval / show
examples/
  sample_pl.txt, heldout_pl.txt   a few dozen short synthetic sentences for a first run
tests/
  test_morphbpe.py
```

## Requirements

- Python 3.10+
- `tokenizers`
- `morfeusz2` (Python bindings of Morfeusz 2 with its default dictionary; if `pip` has no wheel
  for your platform, use the packages from the Morfeusz 2 download page)

```
pip install -r requirements.txt
```

## Running it on your own data

Put raw Polish text in `.txt` files (one file or a directory of them; any line layout).

```
# 1. insert morph boundaries (parallel, one Morfeusz instance per process, resumable)
python -m morphbpe mark --input corpus/ --output marked/ --workers 8

# 2. train BPE on the marked files
python -m morphbpe train --input marked/ --output tok/ --vocab 32768 --special "<|im_start|>" "<|im_end|>"

# 3. evaluate on raw held-out files (.txt: one document per line; .jsonl: {"text": ...})
python -m morphbpe eval --tokenizer tok/ --eval heldout.txt --fit some_other_text.txt

# optional: a smaller vocabulary from the same merges, and a look at the tokens
python -m morphbpe truncate --tokenizer tok/ --output tok-16k/ --vocab 16384
python -m morphbpe show --tokenizer tok/ "Przyjechaliśmy do Krakowa późnym wieczorem."
```

`tok/` holds `tokenizer.json` (a standard HF `tokenizers` file) and `meta.json` (settings, actual
vocabulary size, SHA-256 of the tokenizer file). For a tiny corpus that cannot fill the requested
vocabulary, pass `--allow-smaller`.

A first run on the bundled sentences:

```
python -m morphbpe mark --input examples/sample_pl.txt --output runs/marked
python -m morphbpe train --input runs/marked --output runs/tok --vocab 512 --allow-smaller
python -m morphbpe eval --tokenizer runs/tok --eval examples/heldout_pl.txt --fit examples/sample_pl.txt
```

In code:

```python
from pathlib import Path
from morphbpe.evaluate import MorphBPE

tok = MorphBPE.load(Path("tok"))
ids = tok.encode("Zrobiłbyś mi herbatę?")
assert tok.decode(ids) == "Zrobiłbyś mi herbatę?"
```

Marking is done per distinct word and cached, so its cost grows with the vocabulary of the
corpus rather than its length. Words Morfeusz does not know (and non-Polish words) stay whole
and are handled by BPE alone.

Tests: `python -m unittest discover -s tests` (the pipeline test is skipped when `morfeusz2` is
missing).

## Prior work

- Rico Sennrich, Barry Haddow, Alexandra Birch. *Neural Machine Translation of Rare Words with
  Subword Units.* ACL 2016. Byte-pair encoding for subword vocabularies.
- Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language
  Models are Unsupervised Multitask Learners.* 2019. Byte-level BPE.
- Marcin Woliński. *Morfeusz Reloaded.* LREC 2014. The Morfeusz 2 analyser used for marking.
- The Hugging Face `tokenizers` library for the pre-tokenizer pipeline and the BPE trainer.
