"""trf-track batch parity runner — identical to
scratch/pipeline/parity_batch.py except the Python ground truth runs in the
track-private .venv-trf (spacy 3.8.21 + spacy-curated-transformers 0.3.1 +
torch), so wheel installs never disturb the shared .venv used by other
tracks. Exits non-zero on mismatch.

  OMP_NUM_THREADS=1 .venv-trf/bin/python -I scratch/trf/parity_batch_trf.py <model-dir>

Rust binary: target/release/spacy-rs when present, else target/debug/spacy-rs
(SPACY_RS_BIN overrides). Rebuild `cargo build -p spacy --release` before
running — target/ is shared with concurrent tracks.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

MODEL = sys.argv[1]
ROOT = Path(__file__).resolve().parents[2]
RS_BIN = Path(
    os.environ.get("SPACY_RS_BIN")
    or (ROOT / "target" / "release" / "spacy-rs" if (ROOT / "target" / "release" / "spacy-rs").exists()
        else ROOT / "target" / "debug" / "spacy-rs")
)
PY = ROOT / ".venv-trf" / "bin" / "python"
PARITY = Path(__file__).resolve().parents[1] / "pipeline" / "parity.py"

TEXTS = [
    "Hello world.",
    "",
    "   ",
    "a\n\nb\n\t c",
    "The quick brown fox jumps over the lazy dog.\n\nSecond paragraph with a "
    "URL: https://example.com/path?q=1 and an email test@example.com.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "I can't believe it's not butter! Y'all won't regret it.",
    "Apple is looking at buying U.K. startup for $1 billion. Steve Jobs said: "
    "\"I'm very excited about this deal!\" The deal, which was signed on Jan. 27, "
    "2024, will close by March in San Francisco. Dr. Smith and Ms. Johnson don't "
    "believe it'll cost $3.50 more; they're wrong, aren't they?",
    "\u00a0 NBSP and\u00a0tight\u00a0spaces ,,, \n broken",
    "emoji \U0001F600 test and CJK \u4e2d\u6587\u6d4b\u8bd5 and Russian \u0442\u0435\u0441\u0442",
    "one",
    "(parenthetical) [bracketed] {braced} 'quoted' \"dq\" \u2018sq\u2019",
]

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

failures = 0
for i, text in enumerate(TEXTS):
    py = run([str(PY), "-I", str(PARITY), MODEL, text])
    rs = run([str(RS_BIN), MODEL, text])
    if py.returncode != 0:
        print(f"[{i}] PYTHON ERROR: {py.stderr.strip()[:200]}")
        failures += 1
        continue
    if rs.returncode != 0:
        print(f"[{i}] RUST ERROR: {rs.stderr.strip()[:200]}")
        failures += 1
        continue
    a, b = json.loads(py.stdout), json.loads(rs.stdout)
    if a == b:
        print(f"[{i}] OK  ({len(a['tokens'])} tokens, {len(a['ents'])} ents)")
    else:
        print(f"[{i}] MISMATCH")
        print(f"     text: {text!r}")
        for ti, (ta, tb) in enumerate(zip(a["tokens"], b["tokens"])):
            if ta != tb:
                print(f"     token {ti}: py={ta}\n     token {ti}: rs={tb}")
                break
        if a["ents"] != b["ents"]:
            print(f"     ents: py={a['ents']} rs={b['ents']}")
        if a.get("sents") != b.get("sents"):
            print(f"     sents: py={a.get('sents')} rs={b.get('sents')}")
        if a["text"] != b["text"]:
            print(f"     text: py={a['text']!r} rs={b['text']!r}")
        failures += 1

print(f"\n{'ALL PARITY' if failures == 0 else f'{failures} FAILURES'} across {len(TEXTS)} texts")
sys.exit(1 if failures else 0)
