"""Differential: Language::evaluate (Rust `evaluate` subcommand) vs Python
`nlp.evaluate` on the same .spacy gold corpus (scratch/final/gold50.spacy,
built by gen_corpus.py from en_core_web_sm parses).

  .venv/bin/python -I scratch/final/diff_evaluate.py [model-dir]

Scores compare exactly where they are exact rationals of integer counters
(ents/tag/sents/dep/morph PRFs are quotients of set cardinalities computed
identically on both sides); speed is excluded (wall-clock). Asserts the
spaCy version and the model version.
"""
import json
import math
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

nlp = spacy.load(str(MODEL))
assert nlp.meta["name"] == "core_web_sm" and nlp.meta["version"] == "3.8.0"

py = json.loads((FINAL / "evaluate_python.json").read_text())

rs = subprocess.run(
    [str(RS_BIN), "evaluate", str(MODEL), str(FINAL / "gold50.spacy")],
    capture_output=True, text=True,
)
if rs.returncode != 0:
    print("RUST evaluate ERROR:", rs.stderr.strip()[:400])
    sys.exit(1)
got = json.loads(rs.stdout)

failures = 0
missing = [k for k in py if k not in got]
extra = [k for k in got if k not in py and k != "speed"]
if missing:
    print("MISSING keys in Rust output:", missing)
    failures += len(missing)
if extra:
    print("EXTRA keys in Rust output:", extra)
    failures += len(extra)

for k in py:
    if k not in got:
        continue
    pv, rv = py[k], got[k]
    if k.endswith("_per_type") or k.endswith("_per_feat"):
        # nested {label: {p, r, f}} dicts
        if set(pv.keys()) != set(rv.keys()):
            print(f"[{k}] label sets differ: py={sorted(pv)} rust={sorted(rv)}")
            failures += 1
            continue
        for label in pv:
            for m in ("p", "r", "f"):
                d = abs(pv[label][m] - rv[label][m])
                if d > 1e-12:
                    print(f"[{k}.{label}.{m}] py={pv[label][m]} rust={rv[label][m]}")
                    failures += 1
    else:
        if pv is None or rv is None:
            if pv is not rv:
                print(f"[{k}] py={pv} rust={rv}")
                failures += 1
        elif not math.isclose(pv, rv, rel_tol=0.0, abs_tol=1e-12):
            print(f"[{k}] py={pv!r} rust={rv!r}")
            failures += 1

print("rust speed:", got.get("speed"))
print(f"evaluate differential: {'OK (all scores match, 1e-12)' if failures == 0 else f'{failures} FAILURES'}")
sys.exit(0 if failures == 0 else 1)
