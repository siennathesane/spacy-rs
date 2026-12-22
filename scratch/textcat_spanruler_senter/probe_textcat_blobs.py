"""Probe: train tiny textcat models of each architecture and dump the
serialized thinc blob node trees (names/dims/attrs/params shapes) so the
Rust port knows the exact graph shapes. Also dumps probe predictions.

  .venv/bin/python -I scratch/textcat_spanruler_senter/probe_textcat_blobs.py <out-dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import spacy

assert spacy.__version__ == "3.8.21"

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = [
    ("The service was terrible and slow.", {"NEGATIVE": 1.0}),
    ("I hate this product, it broke immediately.", {"NEGATIVE": 1.0}),
    ("Absolutely fantastic, I love it!", {"POSITIVE": 1.0}),
    ("Great value and wonderful quality.", {"POSITIVE": 1.0}),
    ("This is the best purchase I have made.", {"POSITIVE": 1.0}),
    ("Terrible customer support, never again.", {"NEGATIVE": 1.0}),
    ("The food was disgusting and cold.", {"NEGATIVE": 1.0}),
    ("Delicious meal and friendly staff.", {"POSITIVE": 1.0}),
    ("An amazing experience overall.", {"POSITIVE": 1.0}),
    ("Awful, simply the worst.", {"NEGATIVE": 1.0}),
    ("I love everything about this place.", {"POSITIVE": 1.0}),
    ("Poorly made and disappointing.", {"NEGATIVE": 1.0}),
]

def train(factory, model_cfg, steps=40, threshold=None):
    from spacy.util import fix_random_seed
    from thinc.api import Adam
    fix_random_seed(0)
    nlp = spacy.blank("en")
    cfg = {"model": model_cfg}
    if threshold is not None:
        cfg["threshold"] = threshold
    pipe = nlp.add_pipe(factory, config=cfg)
    from spacy.training import Example
    examples = []
    for text, cats in TRAIN:
        gold = nlp.make_doc(text)
        ex = Example(gold, gold.copy())
        ex.reference.cats.update(cats)
        examples.append(ex)
    pipe.initialize(lambda: examples, nlp=nlp)
    optimizer = Adam(0.001)
    for _ in range(steps):
        losses = {}
        pipe.update(examples, sgd=optimizer, losses=losses)
    return nlp, pipe, examples

def dump_blob(pipe, path):
    import srsly
    from thinc.api import Model
    model = pipe.model
    blob = model.to_bytes()
    Path(path).write_bytes(blob)
    # node tree summary
    import msgpack
    import srsly.msgpack as mp
    data = mp.load(io := __import__("io").BytesIO(blob))
    return data

PROBE = [
    "I love this wonderful product.",
    "Terrible and slow service.",
    "",
    "a",
    "The quality is amazing, staff friendly.",
    "disappointing quality",
]
# thinc NumpyOps.ngrams indexes keys[0] even for zero-length inputs: a
# batch containing an EMPTY doc crashes Python for ngram_size >= 2.
# Ground-truth probes for n>1 therefore exclude the empty text.
def probe_texts(ngram_size, skip_empty=False):
    texts = PROBE if ngram_size <= 1 else [t for t in PROBE if t]
    if skip_empty:
        texts = [t for t in texts if t]
    return texts

def probe_entry(nlp, pipe, name, ngram_size=1, skip_empty=False):
    blank = spacy.blank("en")
    texts = probe_texts(ngram_size, skip_empty)
    docs = [blank.make_doc(t) for t in texts]
    scores = pipe.predict(docs)
    scores = np.asarray(scores)
    pipe.set_annotations(docs, scores)
    docs_out = []
    for doc, text in zip(docs, PROBE):
        docs_out.append({
            "text": text,
            "n_tokens": len(doc),
            "cats": {k: float(v) for k, v in doc.cats.items()},
        })
    entry = {
        "spacy_version": spacy.__version__,
        "labels": list(pipe.labels),
        "cfg": dict(pipe.cfg) if isinstance(pipe.cfg, dict) else {},
        "docs": docs_out,
    }
    # make cfg json-safe
    entry["cfg"] = json.loads(json.dumps(entry["cfg"], default=str))
    with open(OUT / f"{name}_expected.json", "w") as f:
        json.dump(entry, f, indent=1)
    print(name, "labels:", entry["labels"])
    for d in docs_out[:2]:
        print("   ", d["text"][:30], d["cats"])

def blob_summary(path, out_json):
    import io
    import srsly.msgpack as msgpack
    raw = Path(path).read_bytes()
    data = msgpack.loads(raw)
    if isinstance(data, dict):
        data = list(data.values())
    keys = [k.decode() if isinstance(k, bytes) else k for k in [d.get("name", "?") if isinstance(d, dict) else "?" for d in data]]
    summary = {"keys": keys}
    def npy_shape(v):
        # numpy header in msgpack bin: b'\x93NUMPY\x01' + header
        if isinstance(v, (bytes, bytearray)) and v[:5] == b"\x93NUM":
            import struct
            major = v[6]
            hlen = struct.unpack("<H", v[8:10])[0] if major == 1 else struct.unpack("<I", v[8:12])[0]
            off = 10 if major == 1 else 12
            header = v[off:off+hlen].decode("latin1")
            import ast
            d = ast.literal_eval(header.strip())
            return {"descr": d["descr"], "shape": d["shape"]}
        return None
    nodes_out = []
    def walk(obj):
        if isinstance(obj, dict):
            return {k.decode() if isinstance(k, bytes) else k: walk(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [walk(v) for v in obj]
        s = npy_shape(obj)
        return s if s else (obj.decode() if isinstance(obj, bytes) else obj)
    for k in keys:
        summary[k] = walk(data[keys.index(k)])
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1, default=str)

BOW3 = {
    "@architectures": "spacy.TextCatBOW.v3",
    "exclusive_classes": True,
    "length": 262144,
    "ngram_size": 1,
    "no_output_layer": False,
}
BOW2 = {
    "@architectures": "spacy.TextCatBOW.v2",
    "exclusive_classes": False,
    "ngram_size": 2,
    "no_output_layer": False,
}
BOW_NOOUT = {
    "@architectures": "spacy.TextCatBOW.v3",
    "exclusive_classes": False,
    "length": 1000,
    "ngram_size": 1,
    "no_output_layer": True,
}
CNN = {
    "@architectures": "spacy.TextCatCNN.v2",
    "exclusive_classes": True,
    "tok2vec": {
        "@architectures": "spacy.HashEmbedCNN.v2",
        "pretrained_vectors": None,
        "width": 16,
        "depth": 2,
        "embed_size": 500,
        "window_size": 1,
        "maxout_pieces": 3,
        "subword_features": True,
    },
}
CNN_MULTI = {
    "@architectures": "spacy.TextCatCNN.v2",
    "exclusive_classes": False,
    "tok2vec": CNN["tok2vec"],
}
ENSEMBLE = {
    "@architectures": "spacy.TextCatEnsemble.v2",
    "tok2vec": {
        "@architectures": "spacy.Tok2Vec.v2",
        "embed": {
            "@architectures": "spacy.MultiHashEmbed.v2",
            "width": 16,
            "rows": [500, 100, 250, 100],
            "attrs": ["NORM", "PREFIX", "SUFFIX", "SHAPE"],
            "include_static_vectors": False,
        },
        "encode": {
            "@architectures": "spacy.MaxoutWindowEncoder.v2",
            "width": 16,
            "window_size": 1,
            "maxout_pieces": 3,
            "depth": 1,
        },
    },
    "linear_model": {
        "@architectures": "spacy.TextCatBOW.v2",
        "exclusive_classes": False,
        "ngram_size": 1,
        "no_output_layer": True,
    },
}
REDUCE = {
    "@architectures": "spacy.TextCatReduce.v1",
    "exclusive_classes": True,
    "use_reduce_first": False,
    "use_reduce_last": True,
    "use_reduce_max": False,
    "use_reduce_mean": True,
    "tok2vec": CNN["tok2vec"],
}
PARA = {
    "@architectures": "spacy.TextCatParametricAttention.v1",
    "tok2vec": ENSEMBLE["tok2vec"],
    "exclusive_classes": True,
}

cases = [
    ("bow3_exclusive", "textcat", BOW3),
    ("bow2_multilabel", "textcat_multilabel", BOW2),
    ("bow_noout", "textcat_multilabel", BOW_NOOUT),
    ("cnn_exclusive", "textcat", CNN),
    ("cnn_multilabel", "textcat_multilabel", CNN_MULTI),
    ("ensemble", "textcat", ENSEMBLE),
    ("reduce", "textcat", REDUCE),
    ("para_attn", "textcat", PARA),
]

for name, factory, mcfg in cases:
    threshold = 0.5 if factory == "textcat_multilabel" else None
    try:
        nlp, pipe, examples = train(factory, mcfg, threshold=threshold)
    except Exception as e:
        print(name, "TRAIN FAIL:", e)
        continue
    pkg = OUT / f"{name}_pkg"
    nlp.to_disk(str(pkg))
    nlp2 = spacy.load(str(pkg))
    pipe2 = nlp2.get_pipe(nlp.pipeline[0][0])
    _skip_empty = mcfg.get("@architectures") == "spacy.TextCatReduce.v1" and any(
        mcfg.get(k) for k in ("use_reduce_first", "use_reduce_last", "use_reduce_max")
    )
    probe_entry(nlp2, pipe2, name, mcfg.get("ngram_size", 1), _skip_empty)
    blob_summary(pkg / nlp.pipeline[0][0] / "model", OUT / f"{name}_blob.json")
    print(f"  saved {pkg}")
print("done")
