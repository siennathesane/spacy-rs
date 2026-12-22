"""Verify the Rust-written EntityRuler artifacts load identically in Python.

Reads (written by `cargo test -p spacy-pipeline --test entityruler` into
target/tmp spacy-pipeline/entityruler_rust_out/):
  model/cfg + model/patterns.jsonl   (Rust to_disk output)
  patterns.msgpack                   (Rust to_bytes output)

Checks:
  1. Python EntityRuler.from_disk on the Rust-written DIRECTORY produces the
     same ents over the fixture corpus as the committed ground truth
     (entityruler_disk_case.json).
  2. Python EntityRuler.from_bytes on the Rust-written MSGPACK behaves
     identically to Python from_bytes on its own to_bytes for the same ruler
     (same ents, same matcher/phrase key counts).
Run: .venv/bin/python -I scratch/entityruler/verify_rust_output.py
"""
import json
import tempfile
from pathlib import Path

import srsly
import spacy
from spacy.pipeline.entityruler import EntityRuler
from spacy.tokens import Doc, Span

assert spacy.__version__ == "3.8.21"

FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-pipeline/tests/fixtures")
OUT = Path("/Users/sienna/Development/spacy-rs/target/tmp/entityruler_rust_out")

nlp = spacy.blank("en")

docs_spec = {d["name"]: d for d in srsly.read_json(FIXTURES / "entityruler_docs.json")}
disk_case = srsly.read_json(FIXTURES / "entityruler_disk_case.json")


def rebuild(name):
    d = docs_spec[name]
    doc = Doc(nlp.vocab, words=d["words"], spaces=d["spaces"])
    if d["pre_ents"]:
        doc.ents = [Span(doc, s, e, label=lbl) for (lbl, s, e) in d["pre_ents"]]
    return doc


def ents_of(ruler, name):
    doc = ruler(rebuild(name))
    return [[e.label_, e.start, e.end, e.kb_id_, e.id_] for e in doc.ents]


failures = 0

# 1. Rust to_disk directory loads in Python and matches ground truth
rust_dir_ruler = EntityRuler(nlp)
rust_dir_ruler.from_disk(str(OUT / "model"))
for name in disk_case["docs"]:
    got = ents_of(rust_dir_ruler, name)
    want = disk_case["ents"][name]
    if got != want:
        failures += 1
        print(f"FAIL disk dir {name}: rust-loaded ents {got} != ground truth {want}")
cfg_loaded = {
    "overwrite": rust_dir_ruler.overwrite,
    "phrase_matcher_attr": rust_dir_ruler.phrase_matcher_attr,
    "ent_id_sep": rust_dir_ruler.ent_id_sep,
}
print("rust dir cfg as loaded by Python:", cfg_loaded)
assert cfg_loaded["overwrite"] is True
assert cfg_loaded["ent_id_sep"] == "~"
print("1. Rust to_disk dir -> Python from_disk: OK")

# 2. Rust to_bytes payload vs Python's own to_bytes for the same ruler
rust_blob = (OUT / "patterns.msgpack").read_bytes()

# reference ruler: Python-built with the SAME patterns + cfg (from the
# Rust-written model dir, which round-tripped fine)
ref_patterns = list(srsly.read_jsonl(OUT / "model" / "patterns.jsonl"))
ref_ruler = EntityRuler(nlp, overwrite_ents=True, ent_id_sep="~")
ref_ruler.add_patterns(ref_patterns)
ref_blob = ref_ruler.to_bytes()

rust_loaded = EntityRuler(nlp)
rust_loaded.from_bytes(rust_blob)
ref_loaded = EntityRuler(nlp)
ref_loaded.from_bytes(ref_blob)

if len(rust_loaded.matcher) != len(ref_loaded.matcher):
    failures += 1
    print("FAIL: matcher key count differs:", len(rust_loaded.matcher), len(ref_loaded.matcher))
if len(rust_loaded.phrase_matcher) != len(ref_loaded.phrase_matcher):
    failures += 1
    print("FAIL: phrase key count differs:", len(rust_loaded.phrase_matcher), len(ref_loaded.phrase_matcher))
if rust_loaded.patterns != ref_loaded.patterns:
    failures += 1
    print("FAIL: patterns property differs:", rust_loaded.patterns, ref_loaded.patterns)
for name in disk_case["docs"]:
    got = ents_of(rust_loaded, name)
    want = ents_of(ref_loaded, name)
    if got != want:
        failures += 1
        print(f"FAIL from_bytes {name}: {got} != {want}")
print("2. Rust to_bytes -> Python from_bytes vs Python's own bytes: OK "
      f"(matcher keys {len(rust_loaded.matcher)}, phrase keys {len(rust_loaded.phrase_matcher)})")

if failures:
    raise SystemExit(f"{failures} failures")
print("ALL ROUND-TRIP CHECKS PASSED")
