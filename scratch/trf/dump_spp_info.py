"""Dissect fr_dep_news_trf blob + uk state-dict shapes.

Run: .venv-trf/bin/python -I scratch/trf/dump_spp_info.py
"""
import io
import json
import struct
import sys
from pathlib import Path

import srsly

assert sys.version_info[:2] == (3, 12)
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1"
assert md.version("curated-transformers") == "0.1.1"
assert md.version("curated-tokenizers") == "0.0.10"
assert md.version("torch") == "2.9.1"
import torch

FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")


def read_varint(b, p):
    r = 0
    s = 0
    while True:
        x = b[p]
        p += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, p
        s += 7


def wire_fields(b, end):
    p = 0
    while p < end:
        key, p = read_varint(b, p)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, p = read_varint(b, p)
        elif wt == 2:
            ln, p = read_varint(b, p)
            v = b[p : p + ln]
            p += ln
        elif wt == 5:
            v = struct.unpack_from("<f", b, p)[0]
            p += 4
        elif wt == 1:
            v = struct.unpack_from("<d", b, p)[0]
            p += 8
        else:
            raise ValueError(f"wire type {wt}")
        yield fno, wt, v


# ---- fr blob: piece encoder node ----
FR = Path("/tmp/xlmr_wheel/fr_unpacked/fr_dep_news_trf/fr_dep_news_trf-3.8.0")
msg = srsly.msgpack_loads((FR / "transformer/model").read_bytes())
print("== fr nodes ==")
for i, (n, a) in enumerate(zip(msg["nodes"], msg["attrs"])):
    print(f"  [{i}] {n['name']!r} attrs={list(a.keys()) if isinstance(a, dict) else None} dims={n.get('dims') if isinstance(n, dict) else None}")
for i, (n, a) in enumerate(zip(msg["nodes"], msg["attrs"])):
    if n["name"] == "sentencepiece_encoder":
        proto = bytes(a["sentencepiece_processor"])
        (FIX / "fr_sp_model.bin").write_bytes(proto)
        print(f"fr proto: {len(proto)} bytes -> fixtures/fr_sp_model.bin")
        pieces = []
        norm = {}
        for fno, wt, v in wire_fields(proto, len(proto)):
            if fno == 1:
                pp = {}
                for f2, w2, v2 in wire_fields(v, len(v)):
                    if f2 == 1:
                        pp["piece"] = v2.decode("utf-8", "replace")
                    elif f2 == 2:
                        pp["score"] = v2
                    elif f2 == 3:
                        pp["type"] = v2
                pieces.append(pp)
            elif fno == 3:
                for f2, w2, v2 in wire_fields(v, len(v)):
                    if f2 == 2:
                        norm["charsmap_len"] = len(v2)
                        (FIX / "fr_charsmap.bin").write_bytes(v2)
                    else:
                        norm[f2] = v2
        from collections import Counter

        print("fr pieces:", len(pieces), Counter(p.get("type", 1) for p in pieces))
        print("fr first 6:", [(p.get("piece"), p.get("type", 1)) for p in pieces[:6]])
        print("fr normalizer:", norm)

# ---- uk blob: state dict shapes ----
UK = Path("/tmp/xlmr_wheel/uk_unpacked/uk_core_news_trf/uk_core_news_trf-3.8.0")
msg = srsly.msgpack_loads((UK / "transformer/model").read_bytes())
shim = srsly.msgpack_loads(msg["shims"][8][0])
state = torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)
print("\n== uk state dict ==")
print("n tensors:", len(state))
first = list(state.items())[:6]
for k, v in first:
    print(f"  {k}: {tuple(v.shape)} {v.dtype}")
emb = state["curated_encoder.embeddings.inner.word_embeddings.weight"]
print("embedding shape:", tuple(emb.shape))
print("nO from node8:", msg["nodes"][8].get("dims"))
# strided spans attrs
for i, (n, a) in enumerate(zip(msg["nodes"], msg["attrs"])):
    if n["name"] == "with_strided_spans":
        print("strided attrs:", {k: srsly.msgpack_loads(v) for k, v in a.items()})
shim_cfg = srsly.msgpack_loads(msg["shims"][8][0])
cfg = srsly.msgpack_loads(shim_cfg["config"]) if b"config" in shim_cfg else None
print("shim config keys:", list(shim_cfg.keys()))
