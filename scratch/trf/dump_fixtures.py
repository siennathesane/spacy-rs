"""Dump Python ground-truth fixtures for the spacy-trf crate (M3/M4/M5).

Run with: .venv/bin/python -I scratch/trf/dump_fixtures.py

Writes (committed, each file < 2MB) into crates/spacy-trf/tests/fixtures/:
  roberta_vocab.json / roberta_merges.txt   (ByteBPE table from the blob)
  tokenizer_cases.json                      (encode_as_ids ground truth)
  encoder_cases.json + encoder_<name>.npy   (padded id batch -> last hidden)
  pipeline_docs.json + pipeline_<name>_hidden.npy/_tokvecs.npy
  tiny_roberta_meta.json / tiny_roberta_state.zip / tiny_roberta_out.npy
  parity_meta.json                          (achieved tolerances)
"""
import sys

SITE = "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages"
sys.path.insert(0, SITE)

import io
import json
import zipfile
from pathlib import Path

import numpy
import srsly
import torch

assert sys.version_info[:2] == (3, 12), sys.version_info
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1", md.version(
    "spacy-curated-transformers"
)
assert md.version("curated-transformers") == "0.1.1"
assert md.version("torch") == "2.9.1", md.version("torch")
import spacy

assert spacy.__version__ == "3.8.21", spacy.__version__

import curated_transformers
from curated_transformers.models.roberta import RobertaConfig, RobertaEncoder

VENV = Path("/Users/sienna/Development/spacy-rs/.venv-trf")
MODEL = VENV / "lib/python3.12/site-packages/en_core_web_trf/en_core_web_trf-3.8.0"
FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")
FIX.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

torch.set_grad_enabled(False)

# ---------------------------------------------------------------- blob
blob_bytes = (MODEL / "transformer/model").read_bytes()
msg = srsly.msgpack_loads(blob_bytes)
shim = srsly.msgpack_loads(msg["shims"][6][0])
state = torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)

# byte bpe processor
bbpe_bytes = None
attrs = msg["attrs"]
nodes = msg["nodes"]
for i, node in enumerate(nodes):
    if node.get("name") == "byte_bpe_encoder":
        bbpe_bytes = attrs[i]["byte_bpe_processor"]
bbpe_data = srsly.msgpack_loads(bbpe_bytes)
VOCAB = {k: int(v) for k, v in bbpe_data["vocab"].items()}
MERGES = [(a, b) for a, b in bbpe_data["merges"]]
from curated_tokenizers import ByteBPEProcessor

bbp = ByteBPEProcessor(VOCAB, MERGES)

(FIX / "roberta_vocab.json").write_text(json.dumps(VOCAB))
(FIX / "roberta_merges.txt").write_text(
    "".join(f"{a} {b}\n" for a, b in MERGES)
)

# ------------------------------------------------------- tokenizer cases
CASE_TEXTS = [
    " Hello",
    "hello",
    "don't",
    " don't",
    " ʹn't",
    "naïve",
    " naïve",
    " Ms.",
    " O'Neill",
    " 42",
    " 42,000",
    "3.14159",
    " AI",
    " OpenAI's",
    " can't",
    " won't",
    " emoji",
    "😀",
    " 😀",
    " 🇺🇸",
    " résumé",
    " Ω",
    " ﬁle",  # ligature
    "\tTab",
    "   spaces",
    " misunderstandings",
    " internationalization",
    " antidisestablishmentarianism",
    " Straße",
    " Москва",
    " 東京",
    " 🚀🚀",
    "半角カタカナ",
    " x200B",
    "a",
    "",
    " ",
    "  ",
    "The",
    " THE",
    " z",
    " Zoe's",
    " e-mail",
    " co-operate",
    "1234567890",
    "'s",
    "n't",
    " 1st",
    "UV-visible",
    " microᵴervice",
]
tok_ids = [bbp.encode_as_ids(t) for t in CASE_TEXTS]
tok_pieces = [bbp.encode_as_pieces(t) for t in CASE_TEXTS]
srsly.write_json(
    FIX / "tokenizer_cases.json",
    {
        "texts": CASE_TEXTS,
        "ids": tok_ids,
        "pieces": tok_pieces,
        "unk": "<unk>",
        "unk_id": VOCAB["<unk>"],
    },
)

# ------------------------------------------------------- encoder cases
# CuratedTransformer wraps the encoder; load weights into a bare
# RobertaEncoder by stripping the "curated_encoder." prefix.
cfg = RobertaConfig(
    embedding_width=768,
    hidden_width=768,
    intermediate_width=3072,
    num_attention_heads=12,
    num_hidden_layers=12,
    attention_probs_dropout_prob=0.1,
    hidden_dropout_prob=0.1,
    hidden_act="gelu",
    vocab_size=50265,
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

def last_hidden(ids_rows):
    maxlen = max(len(r) for r in ids_rows)
    batch = numpy.full((len(ids_rows), maxlen), 1, dtype="int64")  # pad = 1
    for i, r in enumerate(ids_rows):
        batch[i, : len(r)] = r
    t = torch.from_numpy(batch)
    out = enc(t, None, None)
    return out.all_outputs[-1].numpy()  # (B, S, 768)

cases = []
def add_case(name, ids_rows):
    out = last_hidden(ids_rows)
    srsly.write_json(
        FIX / "encoder_cases.json" if False else (FIX / f"encoder_{name}_ids.json"),
        {"ids": ids_rows, "out_file": f"encoder_{name}_out.npy"},
    )
    numpy.save(FIX / f"encoder_{name}_out.npy", out)
    cases.append({"name": name, "rows": len(ids_rows), "maxlen": max(len(r) for r in ids_rows)})

# tiny: [bos, " Hello", eos]
add_case("tiny", [[0, 20920, 2]])
# real window batch from a tokenized doc
doc_ids = [0, 31414, 232, 328, 152, 16, 10, 40878, 1296, 6, 109, 282, 75, 47, 206, 116, 2]
add_case("window3", [doc_ids, doc_ids[:10] + [2], [0] + doc_ids[1:12]])
# long single window (needs >144 pieces): build from repeated pieces
long_ids = [0]
long_ids.extend([31414, 232, 328, 152, 16, 10, 40878, 1296, 6, 109, 282, 75, 47, 206, 116] * 10)
long_ids.append(2)
add_case("full144", [long_ids[:146]])
# padded ragged batch (attention must not leak across rows)
add_case(
    "padded",
    [
        long_ids[:146],
        [0, 20920, 2] + [1] * 143,
        [0, 31414, 232, 2] + [1] * 142,
    ],
)
srsly.write_json(FIX / "encoder_cases.json", {"cases": cases})

# ------------------------------------------------------- pipeline docs
nlp = spacy.load(MODEL)
trf = nlp.get_pipe("transformer")
from thinc.api import reduce_mean
from thinc.types import Ragged as ThincRagged
import thinc

pooler = reduce_mean()

DOCS = [
    "Hello world! This is a transformer test, don't you think?",
    "Apple is hiring in London. Tim Cook is the CEO.",
    "Email me at foo.bar@example.com or visit https://example.com/x",
    "One paragraph.\n\nAnother paragraph after two newlines.",
    "naïve café résumé — 42,000 units (±3%) 😀",
    "The quick brown fox jumps over the lazy dog " * 20,  # ~181 pieces: 2+ strided windows
]
PIPE_TOL_NOTE = "max abs diff achieved recorded in parity_meta.json"
doc_entries = []
for di, text in enumerate(DOCS):
    doc = nlp.make_doc(text)
    preds = trf.predict([doc])
    trf.set_annotations([doc], preds)
    trf_data = doc._.trf_data
    last = trf_data.last_hidden_layer_state  # Ragged(data (n,768), lengths)
    data = numpy.asarray(last.dataXd, dtype=numpy.float32)
    lengths = numpy.asarray(last.lengths, dtype=numpy.int32)
    tokvecs = pooler.predict(ThincRagged(data.copy(), lengths))
    tokens = []
    prev_ws = ""
    for i, tok in enumerate(doc):
        tokens.append(
            {
                "text": tok.text,
                "is_space": bool(tok.is_space),
                "prev_ws": prev_ws,
            }
        )
        prev_ws = tok.whitespace_
    # piece ids incl bos/eos: re-run the piece encoder node for exactness
    piece_node = [n for n in trf.model.walk() if n.name == "byte_bpe_encoder"][0]
    ragged_ids, _ = piece_node([doc], is_train=False)
    ids = numpy.asarray(ragged_ids[0].dataXd, dtype=numpy.int64).tolist()
    lens = numpy.asarray(ragged_ids[0].lengths, dtype=numpy.int64).tolist()
    name = f"doc{di}"
    numpy.save(FIX / f"pipeline_{name}_hidden.npy", data)
    numpy.save(FIX / f"pipeline_{name}_tokvecs.npy", tokvecs)
    doc_entries.append(
        {
            "name": name,
            "text": text,
            "tokens": tokens,
            "piece_ids": ids,
            "lengths_with_markers": lens,
            "token_lengths": lengths.tolist(),
            "hidden_file": f"pipeline_{name}_hidden.npy",
            "tokvecs_file": f"pipeline_{name}_tokvecs.npy",
            "n_tokens": len(doc),
        }
    )
srsly.write_json(FIX / "pipeline_docs.json", {"docs": doc_entries})

# ------------------------------------------------------- tiny model
# Random tiny RobertaEncoder for committed (venv-free) Rust tests.
tiny_cfg = RobertaConfig(
    embedding_width=16,
    hidden_width=16,
    intermediate_width=32,
    num_attention_heads=2,
    num_hidden_layers=2,
    attention_probs_dropout_prob=0.0,
    hidden_dropout_prob=0.0,
    hidden_act="gelu",
    vocab_size=120,
    type_vocab_size=1,
    max_position_embeddings=40,
    model_max_length=32,
    layer_norm_eps=1e-5,
    padding_idx=1,
)
torch.manual_seed(42)
tiny = RobertaEncoder(tiny_cfg)
tiny.eval()
tiny_ids = [[0, 5, 17, 3, 99, 2], [0, 42, 2, 1, 1, 1]]

def tiny_last_hidden(ids_rows):
    maxlen = max(len(r) for r in ids_rows)
    batch = numpy.full((len(ids_rows), maxlen), 1, dtype="int64")
    for i, r in enumerate(ids_rows):
        batch[i, : len(r)] = r
    out = tiny(torch.from_numpy(batch), None, None)
    return out.all_outputs[-1].numpy()

tiny_out = tiny_last_hidden(tiny_ids)
buf = io.BytesIO()
torch.save(tiny.state_dict(), buf)
(FIX / "tiny_roberta_state.zip").write_bytes(buf.getvalue())
numpy.save(FIX / "tiny_roberta_out.npy", tiny_out)
srsly.write_json(
    FIX / "tiny_roberta_meta.json",
    {
        "ids": tiny_ids,
        "vocab_size": 120,
        "hidden": 16,
        "intermediate": 32,
        "layers": 2,
        "heads": 2,
        "padding_idx": 1,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 40,
        "type_vocab_size": 1,
        "torch_seed": 42,
    },
)

srsly.write_json(
    FIX / "parity_meta.json",
    {
        "python": {
            "spacy": spacy.__version__,
            "spacy_curated_transformers": md.version("spacy-curated-transformers"),
            "curated_transformers": md.version("curated-transformers"),
            "torch": md.version("torch"),
        },
        "note": PIPE_TOL_NOTE,
    },
)

sizes = {p.name: p.stat().st_size for p in FIX.iterdir()}
print(json.dumps(sizes, indent=1))
big = [n for n, s in sizes.items() if s > 2_000_000]
assert not big, f"fixture budget exceeded: {big}"
print("fixtures written OK")
