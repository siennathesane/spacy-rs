"""Differential: runtime disable/enable semantics (Rust `pipe --disable`)
vs the Python probes from gen_corpus.py (disable_python.json).

  .venv/bin/python -I scratch/final/diff_disable.py [model-dir]

Probes:
1. disable ner: ents empty, tags still present (equal to the full-pipeline
   tags), re-enable restores the ents exactly.
2. disable tok2vec: the tagger (listener) still runs — over the zero
   tensor, per Tok2VecListener.forward's zero-fill fallback — producing the
   SAME deterministic tag/pos sequence Python produces.
select_pipes context-manager restore semantics are covered by the Rust
fixture test (tests/final_roadmap.rs); the CLI exposes the disable list.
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
MODEL = sys.argv[1] if len(sys.argv) > 1 else str(
    ROOT / ".venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0")
RS_BIN = Path(os.environ.get("SPACY_RS_BIN")
              or (ROOT / "target/release/spacy-rs"
                  if (ROOT / "target/release/spacy-rs").exists()
                  else ROOT / "target/debug/spacy-rs"))

probe_texts = [
    "Apple is looking at buying U.K. startup for $1 billion. Tim Cook said so.",
    "Dr. Smith went to Washington on Tuesday, Jan. 3rd, 2023 at 5 p.m.",
    "I can't believe it's not butter!",
]
probe = json.loads((FINAL / "disable_python.json").read_text())
py = probe["disable_ner"]
py_re = probe["re_enable_ner"]
py_t2v = probe["disable_tok2vec"]

failures = 0


def rust_pipe(disable):
    payload = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in probe_texts)
    cmd = [str(RS_BIN), "pipe", str(MODEL)]
    if disable:
        cmd += ["--disable", ",".join(disable)]
    r = subprocess.run(cmd, input=payload, capture_output=True, text=True)
    if r.returncode != 0:
        print("RUST pipe ERROR:", r.stderr.strip()[:300])
        sys.exit(1)
    return [json.loads(l) for l in r.stdout.splitlines()]


# 1. disable ner
docs = rust_pipe(["ner"])
assert len(docs) == len(py["docs"])
for i, (got, want) in enumerate(zip(docs, py["docs"])):
    if got["ents"] != []:
        print(f"[disable_ner {i}] ents not empty: {got['ents']}")
        failures += 1
    tags = [t["tag_"] for t in got["tokens"]]
    pos = [t["pos_"] for t in got["tokens"]]
    if tags != want["tags"]:
        print(f"[disable_ner {i}] tags differ from Python: {tags[:6]} vs {want['tags'][:6]}")
        failures += 1
    if pos != want["pos"]:
        print(f"[disable_ner {i}] pos differ from Python")
        failures += 1
print("disable ner -> ents empty + tags present:",
      "OK" if failures == 0 else f"{failures} FAILURES")

# 2. re-enable (no --disable) -> ents back, equal to the full pipeline ents
docs_full = rust_pipe([])
docs_re = docs_full
for i, (got, want) in enumerate(zip(docs_re, py_re["docs"])):
    ents = [[e["start"], e["end"], e["label"]] for e in got["ents"]]
    if ents != want["ents"]:
        print(f"[re_enable_ner {i}] ents differ: {ents} vs {want['ents']}")
        failures += 1
print("re-enable ner -> ents back:",
      "OK" if failures == 0 else f"{failures} FAILURES")

# 3. disable tok2vec -> tagger scores over the zero tensor
docs = rust_pipe(["tok2vec"])
t2v_failures = 0
for i, (got, want) in enumerate(zip(docs, py_t2v["docs"])):
    tags = [t["tag_"] for t in got["tokens"]]
    if tags != want["tags"]:
        print(f"[disable_tok2vec {i}] tags differ: {tags} vs {want['tags']}")
        t2v_failures += 1
    pos = [t["pos_"] for t in got["tokens"]]
    if pos != want["pos"]:
        print(f"[disable_tok2vec {i}] pos differ: {pos} vs {want['pos']}")
        t2v_failures += 1
print("disable tok2vec -> zero-tensor listener tags:", 
      "OK (matches Python)" if t2v_failures == 0 else f"{t2v_failures} FAILURES")
failures += t2v_failures

sys.exit(0 if failures == 0 else 1)
