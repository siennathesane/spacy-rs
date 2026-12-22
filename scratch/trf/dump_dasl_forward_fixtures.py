"""Dump Python ground-truth fixtures for the da/sl REAL-encoder forward parity
(ScratchBPE wheels: da_core_news_trf / sl_core_news_trf 3.8.0).

Run with: OMP_NUM_THREADS=1 .venv-trf/bin/python -I scratch/trf/dump_dasl_forward_fixtures.py
(ground truth: the trf venv + installed wheels; torch runs the curated
RobertaEncoder exactly like the wheels' CamembertTransformer.v1 /
XlmrTransformer.v1 do — both build RobertaConfig + RobertaEncoder)

Writes into crates/spacy-trf/tests/fixtures/ (prefixes da_/sl_):
  {tag}_encoder_cases.json + {tag}_encoder_<name>_{ids.json,out.npy}
      encoder-level parity: padded post-adapter id rows -> last hidden
  {tag}_pipe_docs.json + {tag}_pipe_doc<i>_{hidden,tokvecs}.npy
      full-pipe parity: nlp(doc) through the REAL wheel's transformer pipe
      (with_strided_spans windows + overlap averaging + remove_bos_eos +
      reduce_mean), piece ids/lengths from the chain node
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"

assert sys.version_info[:2] == (3, 12), sys.version_info
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1", md.version("spacy-curated-transformers")
assert md.version("curated-transformers") == "0.1.1", md.version("curated-transformers")
assert md.version("curated-tokenizers") == "0.0.10", md.version("curated-tokenizers")
assert md.version("torch") == "2.9.1", md.version("torch")
import spacy

assert spacy.__version__ == "3.8.21", spacy.__version__

import io
from pathlib import Path

import numpy
import srsly
import torch
from curated_transformers.models.roberta import RobertaEncoder, RobertaConfig

FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")
SP = Path("/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages")
torch.set_grad_enabled(False)

WHEELS = {
    # tag: (wheel dir name, adapter node suffix, real vocab_size, window)
    "da": ("da_core_news_trf", "xlmr_adapter", 50005, 152),
    "sl": ("sl_core_news_trf", "camembert_adapter", 32005, 168),
}


def load_state(wheel_dir):
    blob = srsly.msgpack_loads((wheel_dir / "transformer/model").read_bytes())
    py_idx = [i for i, n in enumerate(blob["nodes"]) if n["name"] == "pytorch"]
    assert len(py_idx) == 1, py_idx
    shim = srsly.msgpack_loads(bytes(blob["shims"][py_idx[0]][0]))
    return torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)


def chain_pieces(trf, docs, adapter_suffix):
    """Piece ids/lengths straight from the
    sentencepiece_encoder>>{adapter} chain node (post-adapter)."""
    node = [n for n in trf.model.walk() if n.name == f"sentencepiece_encoder>>{adapter_suffix}"][0]
    ragged_ids, _ = node(docs, is_train=False)
    out = []
    for r in ragged_ids:
        out.append(
            (
                numpy.asarray(r.dataXd, dtype=numpy.int64).tolist(),
                numpy.asarray(r.lengths, dtype=numpy.int64).tolist(),
            )
        )
    return out


for tag, (wheel, adapter_suffix, vocab_size, window) in WHEELS.items():
    wheel_dir = SP / wheel / f"{wheel}-3.8.0"
    state = load_state(wheel_dir)
    emb = state["curated_encoder.embeddings.inner.word_embeddings.weight"]
    pos = state["curated_encoder.embeddings.inner.position_embeddings.weight"]
    assert tuple(emb.shape) == (vocab_size, 768), (tag, tuple(emb.shape))
    assert tuple(pos.shape) == (514, 768), (tag, tuple(pos.shape))

    cfg = RobertaConfig(
        embedding_width=768,
        hidden_width=768,
        intermediate_width=3072,
        num_attention_heads=12,
        num_hidden_layers=12,
        attention_probs_dropout_prob=0.1,
        hidden_dropout_prob=0.1,
        hidden_act="gelu",
        vocab_size=vocab_size,
        type_vocab_size=1,
        max_position_embeddings=514,
        model_max_length=512,
        layer_norm_eps=1e-5,
        padding_idx=1,
    )
    enc = RobertaEncoder(cfg)
    prefix = "curated_encoder."
    enc.load_state_dict({k[len(prefix):]: v for k, v in state.items()})
    enc.eval()

    def last_hidden(encoder, ids_rows, pad=1):
        maxlen = max(len(r) for r in ids_rows)
        batch = numpy.full((len(ids_rows), maxlen), pad, dtype="int64")
        for i, r in enumerate(ids_rows):
            batch[i, : len(r)] = r
        out = encoder(torch.from_numpy(batch), None, None)
        return out.all_outputs[-1].numpy()

    # ---- full-pipe docs through the REAL wheel ----
    nlp = spacy.load(wheel_dir, exclude=["lemmatizer"])
    trf = nlp.get_pipe("transformer")
    from thinc.api import reduce_mean
    from thinc.types import Ragged as ThincRagged

    pooler = reduce_mean()

    short = srsly.read_json(FIX / f"{tag}_doc.json")
    short_texts = [d["text"] for d in short["docs"]]
    rep = short_texts[0] if tag == "da" else short_texts[0]
    # long doc: repeats past one window (da 152 / sl 168) to exercise the
    # overlap averaging path
    long_text = rep.strip() + " " + (rep.replace("\n", " ") * 14)
    DOCS = short_texts + [long_text]

    docs = [nlp.make_doc(t) for t in DOCS]
    preds = trf.predict(docs)
    trf.set_annotations(docs, preds)
    chain = chain_pieces(trf, docs, adapter_suffix)

    doc_entries = []
    for di, doc in enumerate(docs):
        trf_data = doc._.trf_data
        last = trf_data.last_hidden_layer_state
        data = numpy.asarray(last.dataXd, dtype=numpy.float32)
        lengths = numpy.asarray(last.lengths, dtype=numpy.int32)
        tokvecs = pooler.predict(ThincRagged(data.copy(), lengths))
        tokens = []
        prev_ws = ""
        for tok in doc:
            tokens.append({"text": tok.text, "is_space": bool(tok.is_space), "prev_ws": prev_ws})
            prev_ws = tok.whitespace_
        ids, lens = chain[di]
        name = f"doc{di}"
        numpy.save(FIX / f"{tag}_pipe_{name}_hidden.npy", data)
        numpy.save(FIX / f"{tag}_pipe_{name}_tokvecs.npy", tokvecs)
        doc_entries.append(
            {
                "name": name,
                "text": DOCS[di],
                "tokens": tokens,
                "piece_ids": ids,
                "lengths_with_markers": lens,
                "token_lengths": lengths.tolist(),
                "hidden_file": f"{tag}_pipe_{name}_hidden.npy",
                "tokvecs_file": f"{tag}_pipe_{name}_tokvecs.npy",
                "n_tokens": len(doc),
            }
        )
        print(f"{tag} {name}: tokens={len(doc)} pieces={len(ids)} windows~={-(-len(ids) // (window - (window - 120 if tag == 'da' else 128)))}")
    srsly.write_json(FIX / f"{tag}_pipe_docs.json", {"docs": doc_entries, "window": window})

    # ---- encoder-level cases from the pipe ids above ----
    doc0_ids = doc_entries[0]["piece_ids"]
    long_ids = doc_entries[-1]["piece_ids"]
    cases = []

    def add_case(name, ids_rows):
        out = last_hidden(enc, ids_rows)
        srsly.write_json(FIX / f"{tag}_encoder_{name}_ids.json", {"ids": ids_rows})
        numpy.save(FIX / f"{tag}_encoder_{name}_out.npy", out)
        cases.append({"name": name, "rows": len(ids_rows), "maxlen": max(len(r) for r in ids_rows)})

    add_case("tiny", [doc0_ids])
    add_case(
        "window3",
        [long_ids[:window], doc0_ids, [doc0_ids[0]] + doc0_ids[1:-1][:30] + [doc0_ids[-1]]],
    )
    add_case(
        "padded",
        [
            long_ids[:window],
            doc0_ids + [1] * (window - len(doc0_ids)),
            [doc0_ids[0], long_ids[1], doc0_ids[-1]] + [1] * (window - 3),
        ],
    )
    srsly.write_json(FIX / f"{tag}_encoder_cases.json", {"cases": cases, "padding_idx": 1})
    print(f"{tag}: {len(cases)} encoder cases, pipe docs: {len(doc_entries)}")

sizes = {p.name: p.stat().st_size for p in FIX.iterdir() if p.name.startswith(("da_", "sl_"))}
for n, s in sorted(sizes.items()):
    print(f"{s:>10} {n}")
big = [n for n, s in sizes.items() if s > 2_000_000]
assert not big, f"fixture budget exceeded: {big}"
print("fixtures written OK")
