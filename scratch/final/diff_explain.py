"""Differential: tokenizer.explain (Rust `explain` subcommand) vs Python
`nlp.tokenizer.explain` on the probe texts from gen_corpus.py.

  .venv/bin/python -I scratch/final/diff_explain.py [model-or-lang] ...

Compares the (pattern, token) sequence exactly for the model tokenizer and
the blank("en") tokenizer; char offsets (Rust-only columns) are verified to
be the real token spans in the text (token text at [start, end)).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

ROOT = Path(__file__).resolve().parents[2]
FINAL = Path(__file__).resolve().parent
MODEL = str(ROOT / ".venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0")
RS_BIN = Path(os.environ.get("SPACY_RS_BIN")
              or (ROOT / "target/release/spacy-rs"
                  if (ROOT / "target/release/spacy-rs").exists()
                  else ROOT / "target/debug/spacy-rs"))

probe = json.loads((FINAL / "explain_python.json").read_text())
texts = [
    "I can't believe it's not butter! Y'all won't regret it.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "Jan. 27th, $3.50 (parenthetical) [bracketed] {braced} 'quoted' \"dq\"",
    "The deal, which was signed on Jan. 27, 2024, will close by March in San Francisco.",
    "   a\n\nb\n\t c   ",
    "emoji \U0001F600 test and CJK \u4e2d\u6587 and \u00a0 NBSP",
    "https://example.com/path?q=1&lang=en is a URL, mail test@example.com too.",
    "don't won't can't shouldn't y'all",
    "",
]

failures = 0


def rust_explain(source, text):
    r = subprocess.run([str(RS_BIN), "explain", source], input=text,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"RUST explain ERROR ({source}):", r.stderr.strip()[:200])
        sys.exit(1)
    rows = []
    for line in r.stdout.splitlines():
        pattern, start, end, token = line.split("\t")
        rows.append((pattern, int(start), int(end), token))
    return rows


# 1. model tokenizer: exact (pattern, token) sequence parity
for i, text in enumerate(texts):
    want = [tuple(pair) for pair in probe["model"][i]]
    got = rust_explain(MODEL, text)
    got_pairs = [(p, t) for p, _, _, t in got]
    if got_pairs != want:
        failures += 1
        print(f"[model {i}] MISMATCH")
        for j, (w, g) in enumerate(zip(want, got_pairs)):
            if w != g:
                print(f"    {j}: python={w} rust={g}")
        if len(want) != len(got_pairs):
            print(f"    length: python={len(want)} rust={len(got_pairs)}")
print("explain model tokenizer:", "OK" if failures == 0 else f"{failures} FAILURES")

# 2. blank("en") tokenizer rules via a lang code
m_failures = 0
for i, text in enumerate(texts):
    want = [tuple(pair) for pair in probe["blank_en"][i]]
    got = rust_explain("en", text)
    got_pairs = [(p, t) for p, _, _, t in got]
    if got_pairs != want:
        m_failures += 1
        print(f"[blank_en {i}] MISMATCH")
        for j, (w, g) in enumerate(zip(want, got_pairs)):
            if w != g:
                print(f"    {j}: python={w} rust={g}")
print("explain blank(en) lang code:", "OK" if m_failures == 0 else f"{m_failures} FAILURES")
failures += m_failures

# 3. offsets: each token's text must sit exactly at [start, end)
o_failures = 0
for i, text in enumerate(texts):
    got = rust_explain(MODEL, text)
    for pattern, start, end, token in got:
        if text[start:end] != token:
            print(f"[offsets {i}] text[{start}:{end}] = {text[start:end]!r} != {token!r}")
            o_failures += 1
print("explain char offsets:", "OK (real spans)" if o_failures == 0 else f"{o_failures} FAILURES")
failures += o_failures

sys.exit(0 if failures == 0 else 1)
