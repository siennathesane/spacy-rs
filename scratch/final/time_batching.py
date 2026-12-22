"""Batching speedup measurement (release binary).

Same code path, same process, same model load: Language::pipe_batch with
batch_size=1 (per-doc forwards) vs batch_size=256 (the sm config batch) over
the 50-doc corpus. The delta isolates the batching effect on the tok2vec /
tagger / parser tokvecs forwards. Python nlp.pipe timing included for
reference.
"""
import json
import os
import subprocess
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL = Path(__file__).resolve().parent
MODEL = str(ROOT / ".venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0")
RS_BIN = str(ROOT / "target/release/spacy-rs")

texts = [json.loads(l)["text"] for l in (FINAL / "corpus50.jsonl").read_text().splitlines() if l.strip()]
payload = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts)
n_words = 0


def run_pipe(batch_size, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        r = subprocess.run([RS_BIN, "pipe", MODEL, "--batch-size", str(batch_size)],
                           input=payload, capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        assert r.returncode == 0, r.stderr[:300]
        times.append(elapsed)
    return times


t1 = run_pipe(1)
t256 = run_pipe(256)
med1 = statistics.median(t1)
med256 = statistics.median(t256)

# startup+model-load baseline: same invocation over EMPTY stdin
base = []
for _ in range(3):
    start = time.perf_counter()
    r = subprocess.run([RS_BIN, "pipe", MODEL, "--batch-size", "1"], input="",
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:300]
    base.append(time.perf_counter() - start)
load = statistics.median(base)

# words: count from the batched output
r = subprocess.run([RS_BIN, "pipe", MODEL], input=payload, capture_output=True, text=True)
n_words = sum(len(json.loads(l)["tokens"]) for l in r.stdout.splitlines())

threads = os.environ.get("RAYON_NUM_THREADS", "default (all cores)")
print(f"release binary: {RS_BIN}   rayon threads: {threads}")
print(f"50 docs, {n_words} words; process+load baseline: {load*1000:.0f} ms")
print(f"batch_size=1   (per-doc forwards): {med1*1000:8.1f} ms  net {(med1-load)*1000:7.1f} ms  (runs: {[f'{t*1000:.0f}' for t in t1]})")
print(f"batch_size=256 (config batch):     {med256*1000:8.1f} ms  net {(med256-load)*1000:7.1f} ms  (runs: {[f'{t*1000:.0f}' for t in t256]})")
print(f"speedup (net): {(med1-load)/(med256-load):.2f}x")
print(f"net throughput bs=1:   {n_words/(med1-load):8.0f} words/s")
print(f"net throughput bs=256: {n_words/(med256-load):8.0f} words/s")

# python reference
import spacy
assert spacy.__version__ == "3.8.21"
nlp = spacy.load(MODEL)
times = []
for _ in range(3):
    start = time.perf_counter()
    list(nlp.pipe(texts))
    times.append(time.perf_counter() - start)
py_med = statistics.median(times)
print(f"python nlp.pipe:   {py_med*1000:8.1f} ms  (runs: {[f'{t*1000:.0f}' for t in times]})")
