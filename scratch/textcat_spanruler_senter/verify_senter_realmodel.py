"""Compare the Rust CLI's senter output on the enabled-senter copy of
sv_core_news_sm against the Python ground truth (sents + is_sent_start)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RS = ROOT / "target" / "debug" / "spacy-rs"
PKG = Path(__file__).parent / "sv_core_news_sm_senter_enabled"
EXPECTED = Path(__file__).parent / "senter_realmodel_expected.json"

expected = json.loads(EXPECTED.read_text())
failures = 0
for doc_entry in expected["docs"]:
    text = doc_entry["text"]
    out = subprocess.run(
        [str(RS), str(PKG), text],
        capture_output=True, text=True, check=True,
    )
    got = json.loads(out.stdout)
    exp_sents = doc_entry["sents"]
    got_sents = got.get("sents", [])
    ok = True
    if len(got_sents) != len(exp_sents):
        ok = False
        print(f"MISMATCH sent count {text[:30]!r}: rust={got_sents} py={exp_sents}")
        failures += 1
    else:
        for g, e in zip(got_sents, exp_sents):
            if g["start"] != e["start"] or g["end"] != e["end"]:
                ok = False
                print(f"MISMATCH sent bounds {text[:30]!r}: rust={got_sents} py={exp_sents}")
                failures += 1
                break
    exp_starts = doc_entry["is_sent_start"]
    got_starts = [t["is_sent_start"] for t in got["tokens"]]
    if got_starts != exp_starts:
        ok = False
        diffs = [(i, g, e) for i, (g, e) in enumerate(zip(got_starts, exp_starts)) if g != e]
        print(f"MISMATCH is_sent_start {text[:30]!r}: {diffs[:8]}")
        failures += 1
    if ok:
        print(f"OK {text[:40]!r}: sents={[ (s['start'], s['end']) for s in got_sents ]}")
print(f"{'FAIL' if failures else 'PASS'}: {failures} mismatches over {len(expected['docs'])} texts")
sys.exit(1 if failures else 0)
