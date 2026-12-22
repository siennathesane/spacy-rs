"""M1 (XLM-R): dissect the zh_core_web_trf transformer component blob.

Run with: .venv-trf/bin/python -I scratch/trf/dissect_xlmr_blob.py
Ground truth: /tmp/xlmr_wheel/zh_unpacked (unzipped wheel zh_core_web_trf-3.8.0).

Prints:
  - thinc node names + attr keys of the transformer/model blob
  - the piece-encoder node name, its attrs, sentencepiece proto byte stats
  - a minimal protobuf-wire decode of the SentencePiece ModelProto header
    fields (trainer_spec, normalizer_spec) + piece type histogram
  - XLM-R config from the wheel's config.cfg + state_dict shape facts
"""
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import srsly

assert sys.version_info[:2] == (3, 12), sys.version
import importlib.metadata as md

for pkg, ver in [
    ("spacy-curated-transformers", "0.3.1"),
    ("curated-transformers", "0.1.1"),
    ("curated-tokenizers", "0.0.10"),
    ("spacy", "3.8.21"),
    ("thinc", "10.0.0"),
]:
    got = md.version(pkg)
    assert got == ver, f"{pkg}: {got} != {ver}"

BLOB = Path(
    "/tmp/xlmr_wheel/uk_unpacked/uk_core_news_trf/uk_core_news_trf-3.8.0/transformer/model"
)
CFG = BLOB.parent / "cfg"
FIXTURES = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")

print("== transformer/cfg ==")
print(CFG.read_text())

blob = BLOB.read_bytes()
root = srsly.msgpack_loads(blob)
print("\n== blob top keys ==", list(root.keys()))
nodes = root["nodes"]
print("== node names ==")
for i, (n, a, sh) in enumerate(zip(nodes, root["attrs"], root["shims"])):
    name = n["name"] if isinstance(n, dict) and "name" in n else n
    akeys = list(a.keys()) if isinstance(a, dict) else None
    shimkeys = None
    if isinstance(sh, list) and sh and isinstance(sh[0], (bytes, bytearray)):
        try:
            shimkeys = list(srsly.msgpack_loads(bytes(sh[0])).keys())
        except Exception as e:
            shimkeys = f"decode failed: {e}"
    print(f"  [{i}] {name!r} attrs={akeys} shims={shimkeys} dims={n.get('dims') if isinstance(n, dict) else None}")

# piece encoder node
for i, (n, a) in enumerate(zip(nodes, root["attrs"])):
    name = n["name"]
    if name == "sentencepiece_encoder":
        print(f"\n== piece encoder node [{i}] {name!r} ==")
        for k, v in a.items():
            if isinstance(v, (bytes, bytearray)):
                print(f"  attr {k!r}: bytes len={len(v)}")
            else:
                print(f"  attr {k!r}: {v!r}")
        spp_bytes = a.get("sentencepiece_processor")
        assert spp_bytes is not None
        # thinc serialize_attr stores msgpack-encoded bytes? For bbpe it was
        # msgpack of {"vocab","merges"}; for SPP serialize returns to_protobuf()
        # raw bytes, which thinc wraps as msgpack `bin`. Peek at the first
        # bytes to see if it's raw protobuf (field 1 = pieces) or msgpack.
        head = bytes(spp_bytes[:16])
        print("  first bytes:", head.hex(" "))
        if spp_bytes[0] in (0x91, 0x81, 0x82, 0x83, 0xC4):  # msgpack markers
            payload = srsly.msgpack_loads(bytes(spp_bytes))
            if isinstance(payload, (bytes, bytearray)):
                proto = bytes(payload)
                wrap = "msgpack(bin)"
            else:
                raise SystemExit(f"unexpected spp payload type {type(payload)}")
        else:
            proto = bytes(spp_bytes)
            wrap = "raw"
        print(f"  spp payload: wrap={wrap} proto_len={len(proto)}")
        (FIXTURES / "uk_sp_model.bin").write_bytes(proto)
        print(f"  wrote {FIXTURES}/uk_sp_model.bin ({len(proto)} bytes)")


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


print("\n== ModelProto top-level fields ==")
pieces = []  # (piece, score, type)
trainer = {}
norm = {}
for fno, wt, v in wire_fields(proto, len(proto)):
    if fno == 1:  # pieces
        pp = {}
        sc = 0.0
        ty = 1
        for f2, w2, v2 in wire_fields(v, len(v)):
            if f2 == 1:
                pp["piece"] = v2.decode("utf-8", "replace")
            elif f2 == 2:
                sc = v2
            elif f2 == 3:
                ty = v2
        pieces.append((pp.get("piece"), sc, ty))
    elif fno == 2:  # trainer_spec
        for f2, w2, v2 in wire_fields(v, len(v)):
            trainer[f2] = v2 if f2 != 3 else v2  # keep raw for nested
    elif fno == 3:  # normalizer_spec
        for f2, w2, v2 in wire_fields(v, len(v)):
            if f2 == 2:
                norm["precompiled_charsmap_len"] = len(v2)
                norm["charsmap_head"] = v2[:8].hex(" ")
                (FIXTURES / "uk_charsmap.bin").write_bytes(v2)
            else:
                norm[f2] = v2
    else:
        print(f"  (other ModelProto field {fno} wt={wt} len={len(v) if isinstance(v,(bytes,bytearray)) else v})")

print(f"pieces: {len(pieces)}")
from collections import Counter

print("piece type histogram:", Counter(t for _, _, t in pieces))
print("first 6 pieces:", pieces[:6])
print("last 6 pieces:", pieces[-6:])
n_control = [p for p, s, t in pieces if t == 3]
print("control pieces:", n_control)
n_unknown = [p for p, s, t in pieces if t == 2]
print("unknown pieces:", n_unknown)
n_byte = [p for p, s, t in pieces if t == 5]
print("byte pieces count:", len(n_byte), n_byte[:8])
n_userdef = [p for p, s, t in pieces if t == 4]
print("user-defined count:", len(n_userdef), n_userdef[:10])
print("trainer_spec raw fields:", {k: (len(v) if isinstance(v, (bytes, bytearray)) else v) for k, v in trainer.items()})
print("normalizer_spec fields:", {k: (v if not isinstance(v, (bytes, bytearray)) else len(v)) for k, v in norm.items()})

# model config: config.cfg transformer section
cfgtxt = (BLOB.parent.parent / "config.cfg").read_text()
print("\n== config.cfg [components.transformer] ==")
inblock = False
for line in cfgtxt.splitlines():
    if line.startswith("["):
        inblock = "transformer" in line
    if inblock and line.strip() and not line.startswith("#"):
        print("  ", line)
