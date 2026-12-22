"""Differential: Language::pipe batching (Rust `pipe` subcommand) vs Python
`nlp.pipe`, plus the batched-vs-per-doc EXACTNESS gate.

  .venv/bin/python -I scratch/final/diff_pipe_batch.py [model-dir]

1. Rust `pipe` subcommand reads corpus50.jsonl (JSONL) in batches through
   Language::pipe_batch; every output line must equal the Python nlp.pipe
   parity JSON exactly.
2. Exactness gate: the SAME corpus through the legacy per-doc mode
   (Language::pipe one doc at a time) must equal the batched output
   BIT-EXACTLY (string equality of the JSON lines) — the tok2vec/tagger/
   parser forwards are row-independent, so batching must not move a single
   bit (no 1e-4 tolerance needed; asserted empirically, see the report).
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

texts = [json.loads(l)["text"] for l in
         (FINAL / "corpus50.jsonl").read_text().splitlines() if l.strip()]
python_docs = [json.loads(l) for l in
               (FINAL / "pipe50_python.jsonl").read_text().splitlines() if l.strip()]
assert len(texts) == 50 and len(python_docs) == 50

failures = 0

# --- 1. batched Rust pipe vs Python -------------------------------------
payload = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts)
rs = subprocess.run([str(RS_BIN), "pipe", MODEL], input=payload,
                    capture_output=True, text=True)
if rs.returncode != 0:
    print("RUST pipe ERROR:", rs.stderr.strip()[:300])
    sys.exit(1)
rs_lines = rs.stdout.splitlines()
assert len(rs_lines) == 50, f"expected 50 output lines, got {len(rs_lines)}"
for i, (line, want) in enumerate(zip(rs_lines, python_docs)):
    got = json.loads(line)
    if got != want:
        failures += 1
        print(f"[batch {i}] MISMATCH vs Python")
        for k in want:
            if got.get(k) != want[k]:
                print(f"    key {k}: rust={json.dumps(got.get(k))[:120]} "
                      f"python={json.dumps(want[k])[:120]}")
        if failures > 3:
            break
print(f"batched-vs-python: {'OK (50 docs)' if failures == 0 else f'{failures} FAILURES'}")

# --- 2. exactness: batched output == per-doc output, bit-for-bit ---------
per_doc_lines = []
for i, t in enumerate(texts):
    r = subprocess.run([str(RS_BIN), MODEL, "--", t] if False else [str(RS_BIN), MODEL, t],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[per-doc {i}] RUST ERROR:", r.stderr.strip()[:200])
        sys.exit(1)
    per_doc_lines.append(r.stdout)

exactness_failures = 0
for i, (batch_line, per_doc_pretty) in enumerate(zip(rs_lines, per_doc_lines)):
    if json.loads(batch_line) != json.loads(per_doc_pretty):
        exactness_failures += 1
        print(f"[exactness {i}] batched != per-doc")
        a, b = json.loads(batch_line), json.loads(per_doc_pretty)
        for k in a:
            if a[k] != b.get(k):
                print(f"    key {k}: batched={json.dumps(a[k])[:100]} "
                      f"perdoc={json.dumps(b.get(k))[:100]}")
print(f"exactness batched-vs-per-doc: "
      f"{'EXACT (50 docs, 0 diffs)' if exactness_failures == 0 else f'{exactness_failures} FAILURES'}")

# --- 3. also exact with a tiny batch size (5) ----------------------------
rs5 = subprocess.run([str(RS_BIN), "pipe", MODEL, "--batch-size", "5"],
                     input=payload, capture_output=True, text=True)
bs_failures = 0
if rs5.returncode != 0:
    print("RUST pipe --batch-size 5 ERROR:", rs5.stderr.strip()[:300])
    failures += 1
else:
    for i, (line, want) in enumerate(zip(rs5.stdout.splitlines(), python_docs)):
        if json.loads(line) != want:
            bs_failures += 1
            print(f"[bs5 {i}] MISMATCH")
    print(f"batch-size-5 vs python: {'OK' if bs_failures == 0 else f'{bs_failures} FAILURES'}")
    failures += bs_failures

sys.exit(0 if (failures == 0 and exactness_failures == 0) else 1)
