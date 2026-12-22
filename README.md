# spacy-rs

A Rust port of the [spaCy](https://spacy.io/) v3.8.21 inference engine,
targeting **feature parity** with Python spaCy for running trained
pipelines: faster inference, same outputs.

All rights of spaCy are retained by [Explosion AI](https://explosion.ai/) and
the licensed contributors.

## Status

**76 of 88 catalogued Explosion model families pass the parity matrix**
(see [docs/MODEL_MATRIX.md](docs/MODEL_MATRIX.md)); the rest are
policy-excluded or documented below. Every ported behavior is validated by
differential tests against fixtures generated from the real Python
implementation — see [Development](#development).

| Crate | Contents |
|---|---|
| `spacy-strings` | StringStore, murmurhash variants, reserved symbol table |
| `spacy-core` | Vocab, Lexeme, Doc/Token/Span, Morphology, SpanGroups, DocBin, extensions |
| `spacy-tokenizer` | tokenizer algorithm + generated rule data for 75 languages |
| `spacy-syntax` | arc-eager parser (greedy + beam), NER, tagger state machines, deprojectivize |
| `spacy-nn` | thinc forward passes, model blob deserialization (incl. torch.save shims) |
| `spacy-vectors` | Vectors (default + floret), similarity |
| `spacy-matcher` | user-facing `Matcher` / `PhraseMatcher` |
| `spacy-trf` | transformer inference (burn): RoBERTa/XLM-R/BERT encoders, ByteBPE/SentencePiece/WordPiece |
| `spacy-pymorphy` | pymorphy3 engine (OpenCorpora DAWG) for ru/uk lemmatization |
| `spacy-el` | EntityLinker knowledge base + pluggable `CandidateSource` (OpenSearch-ready) |
| `spacy-pipeline` | confection config parser, model package loading, all pipe components |
| `spacy` | CLI (`doc.to_json()`-compatible JSON, `pipe`, `evaluate`, `explain`) |

## Model support

- **sm, md, lg, trf** — all supported tiers. md/lg pull in static vectors,
  floret vectors, and beam decoding; trf runs pure-Rust transformer
  inference (burn) with WordPiece/SentencePiece/ByteBPE parity.
- **en_core_web_hftrf** — unsupported: ships the spacy-transformers/HF
  stack (a distinct 503MB state-dict format), documented in the matrix.
- See [docs/MODEL_MATRIX.md](docs/MODEL_MATRIX.md) for per-model results
  across 88 catalogued Explosion model families.

## Language support

Rule data for **75 languages** is generated from spaCy's source and
parity-tested per language (39,946-case tokenizer corpus, zero mismatches);
Chinese ships a ported native character segmenter.

**Not supported**: languages whose spaCy tokenizers require external
Python NLP libraries — Japanese (SudachiPy), Korean (MeCab), Thai
(PyThaiNLP), Vietnamese (pyvi). Use Python spaCy for these.

## Development

Reference source: vendored as git submodules (`vendor/spaCy` pinned to
`release-v3.8.21`, `vendor/spacy-transformers`) — after cloning run
`git submodule update --init`.

```sh
cargo test --workspace

# Python ground truth (built FROM the vendored submodule, not PyPI):
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python vendor/spaCy
uv pip install --python .venv/bin/python \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# CLI:
cargo run -p spacy -- /path/to/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0 "Some text"
```

Fixture generators live in `scratch/<crate>/` (Python scripts run with the
venv); fixtures are committed under `crates/*/tests/fixtures/`.
The model parity matrix regenerates via `scratch/matrix/run_matrix.py`.

Error-handling convention: flat hand-rolled `Error` enums per crate —
no `anyhow`, no `thiserror`, no error trees.
