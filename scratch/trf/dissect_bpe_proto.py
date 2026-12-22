"""Dissect raw SentencePiece ModelProto: trainer_spec, normalizer_spec, pieces."""
import struct, sys
from pathlib import Path

def rd_varint(b, p):
    r = 0; s = 0
    while True:
        byte = b[p[0]]; p[0] += 1
        r |= (byte & 0x7F) << s
        if not byte & 0x80:
            return r
        s += 7

def fields(b):
    p = [0]; out = []
    while p[0] < len(b):
        key = rd_varint(b, p); fno, wt = key >> 3, key & 7
        if wt == 0:
            out.append((fno, rd_varint(b, p)))
        elif wt == 2:
            ln = rd_varint(b, p); out.append((fno, b[p[0]:p[0]+ln])); p[0] += ln
        elif wt == 5:
            out.append((fno, struct.unpack("<f", b[p[0]:p[0]+4])[0])); p[0] += 4
        elif wt == 1:
            p[0] += 8
        else:
            raise ValueError(wt)
    return out

TYPENAMES = {1: "NORMAL", 2: "UNKNOWN", 3: "CONTROL", 4: "USER_DEFINED", 5: "UNUSED", 6: "BYTE"}
MT = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR"}

for name in ["da_core_news_trf", "sl_core_news_trf"]:
    raw = Path(f"/tmp/{name}_sp.proto").read_bytes()
    pieces = []
    trainer = None
    normalizer = None
    for fno, v in fields(raw):
        if fno == 1:
            t, score, typ = "", 0.0, 1
            for pf, pv in fields(v):
                if pf == 1: t = pv.decode("utf-8")
                elif pf == 2: score = pv
                elif pf == 3: typ = pv
            pieces.append((t, score, typ))
        elif fno == 2: trainer = v
        elif fno == 3: normalizer = v
    print("=" * 30, name)
    print("pieces:", len(pieces))
    tf = {}
    for fno, v in fields(trainer):
        tf[fno] = v
    print("trainer_spec: model_type=%s(%s) vocab=%s byte_fallback=%s" % (
        tf.get(3), MT.get(tf.get(3)), tf.get(2), tf.get(35, 0)))
    print("  ids: unk=%s bos=%s eos=%s pad=%s" % (tf.get(40, 0), tf.get(41, 1), tf.get(42, 2), tf.get(43, -1)))
    for fno, v in sorted(tf.items()):
        if fno not in (3, 2, 35, 40, 41, 42, 43):
            print(f"  trainer other field {fno} = {v if not isinstance(v, bytes) else v[:40]}")
    nrm = fields(normalizer) if normalizer else []
    nrm_d = {}
    for fno, v in nrm:
        nrm_d[fno] = v
    print("normalizer_spec: name=%s precompiled_bytes=%s add_dummy=%s rm_extra=%s escape=%s" % (
        nrm_d.get(1, "nmt_nfkc"), len(nrm_d.get(2, b"")), nrm_d.get(3, 1), nrm_d.get(4, 1), nrm_d.get(5, 1)))
    # piece types histogram
    hist = {}
    for t, s, ty in pieces:
        hist[TYPENAMES.get(ty, ty)] = hist.get(TYPENAMES.get(ty, ty), 0) + 1
    print("piece types:", hist)
    print("first 15 pieces:", [(t, TYPENAMES.get(ty, ty), round(s, 3)) for t, s, ty in pieces[:15]])
    print("last 5 pieces:", [(t, TYPENAMES.get(ty, ty), round(s, 3)) for t, s, ty in pieces[-5:]])
    # score distribution: BPE pieces get -log prob ranks (increasing scores)
    norms = [(i, t, s, ty) for i, (t, s, ty) in enumerate(pieces) if ty == 1]
    print("NORMAL ids range: first=%s last=%s" % (norms[0][:3], norms[-1][:3]))
    print("NORMAL scores monotonic increasing?", all(norms[i+1][2] > norms[i][2] for i in range(len(norms)-1)))
    print("sample scores idx 100, 1000, 10000, 30000:", [(i, round(s,4)) for i, t, s, ty in norms if i in (100, 1000, 10000, 30000, len(norms)-1)])
    # any pieces containing the space symbol
    sp2581 = sum(1 for t, s, ty in pieces if "\u2581" in t)
    print("pieces containing U+2581:", sp2581)
