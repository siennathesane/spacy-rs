# spacy-rs

A Rust port of the [spaCy](https://spacy.io/) v3.8.21 inference engine,
targeting **feature parity** with Python spaCy for running trained
pipelines: faster inference, same outputs.

Training, backprop, and spaCy's Python plugin registry are not planned by
design — this is a runtime/inference library. This project is not designed
to be a replacement for spaCy, or to compete with spaCy in any way, but to
make spaCy's incredibly powerful models and pipelines available to Rust
workloads.

Features beyond what spaCy provides are out of scope for this project.

## Status

Port is in progress, developed crate-by-crate with differential testing
against Python spaCy (every ported behavior is validated against fixtures
generated from the real implementation — see [Development](#development)).

| Crate | Contents | Status |
|---|---|---|
| `spacy-strings` | StringStore, murmurhash, reserved symbol table | ported, tested |
| `spacy-core` | Vocab, Lexeme, Doc/Token/Span, Morphology | ported, tested |
| `spacy-tokenizer` | tokenizer algorithm, English + generated rule data | ported, tested |
| `spacy-syntax` | arc-eager parser, NER, tagger state machines, scoring | ported, tested |
| `spacy-pipeline` | confection config parser, model package loading, pipes, attribute ruler, lemmatizer | ported, tested |
| `spacy` | CLI (JSON output compatible with `doc.to_json()`) | ported |
| `spacy-nn` | thinc forward passes, model blob deserialization | **in progress** |

## Model support

- **sm, md, lg** — supported targets. md/lg pull in: beam decoding,
  static vectors (`include_static_vectors`), and the EditTree lemmatizer.
- **trf** — planned (maybe), via a pure-Rust transformer implementation
  (burn) incl. WordPiece/SentencePiece tokenizer parity.

## Language support

Language rule data (tokenizer exceptions, affix regexes, stop words, norms)
is generated from spaCy's source, so the engine is language-agnostic.
Current state:

**Supported**
- English — complete.
- All rule-tokenizer languages (Spanish, German, French, Chinese, Russian,
  etc.) — planned; data generation is automated per language.

**Not supported**
Languages whose spaCy tokenizers depend on external Python NLP libraries —
Japanese (SudachiPy), Korean (MeCab), Thai (PyThaiNLP), Vietnamese,
Khmer, and similar. Use Python spaCy for these.

## Roadmap

1. spacy-nn completion + end-to-end sm parity run
2. User-facing `Matcher` / `PhraseMatcher` → EntityRuler, SpanRuler
3. `Doc.spans` → SpanCategorizer, SpanFinder; TextCategorizer
4. Vectors loading + `StaticVectors` + similarity (md/lg critical path)
5. Beam decoding (md/lg); non-projective `deprojectivize` (required even
   for sm — the model emits `label||head-label` encodings that Python
   strips at annotation time)
6. Senter, EditTreeLemmatizer, Morphologizer full test coverage
7. DocBin / Doc serialization, `nlp.pipe` batching (rayon), runtime
   disable/enable, `nlp.evaluate`, `tokenizer.explain()`
8. Extension attributes + hook/callback registry
9. Entity linking (bundled-KB loader first; pluggable candidate-generation
   backend for external stores such as OpenSearch later)
10. Per-language rule data + tokenizer parity suites
11. Transformer (trf) support via burn — maybe

## Development

Reference source: vendored as a git submodule at `vendor/spaCy`, pinned to
tag `release-v3.8.21` (commit `cb8edd439`) — after cloning run
`git submodule update --init`.

```sh
cargo test --workspace          # after spacy-nn lands; otherwise per-crate:
cargo test -p spacy-tokenizer   # etc.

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

Error-handling convention: flat hand-rolled `Error` enums per crate —
no `anyhow`, no `thiserror`, no error trees.
