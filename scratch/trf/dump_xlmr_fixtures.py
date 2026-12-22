"""Dump Python ground-truth fixtures for the SentencePiece (XLM-R) port.

Run with: .venv-trf/bin/python -I scratch/trf/dump_xlmr_fixtures.py
(ground truth: the trf venv + unpacked uk_core_news_trf / fr_dep_news_trf
3.8.0 wheels under /tmp/xlmr_wheel)

Writes into crates/spacy-trf/tests/fixtures/:
  uk_sp_model.bin / fr_sp_model.bin       (raw SentencePiece ModelProto)
  xlmr_piece_cases.json                   (uk spp encode ground truth, 100+ cases)
  camembert_piece_cases.json              (fr spp encode ground truth)
  tiny_sp_model.bin / tiny_sp_meta.json   (synthetic unigram model, venv-free tests)
  tiny_sp_bytefallback_model.bin + cases  (byte-fallback variant)
  xlmr_pipeline_docs.json + xlmr_pipeline_docN_{hidden,tokvecs}.npy
  xlmr_encoder_cases.json + xlmr_encoder_<name>_{ids.json,out.npy}
  tiny_xlmr_state.zip / tiny_xlmr_meta.json / tiny_xlmr_out.npy
  xlmr_parity_meta.json
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy
import srsly
import torch

assert sys.version_info[:2] == (3, 12), sys.version_info
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1", md.version("spacy-curated-transformers")
assert md.version("curated-transformers") == "0.1.1", md.version("curated-transformers")
assert md.version("curated-tokenizers") == "0.0.10", md.version("curated-tokenizers")
assert md.version("torch") == "2.9.1", md.version("torch")
import spacy

assert spacy.__version__ == "3.8.21", spacy.__version__

import curated_transformers
from curated_transformers.models.roberta import RobertaConfig, RobertaEncoder

FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")
FIX.mkdir(parents=True, exist_ok=True)
UK = Path("/tmp/xlmr_wheel/uk_unpacked/uk_core_news_trf/uk_core_news_trf-3.8.0")
FR = Path("/tmp/xlmr_wheel/fr_unpacked/fr_dep_news_trf/fr_dep_news_trf-3.8.0")
torch.set_grad_enabled(False)

from curated_tokenizers import SentencePieceProcessor

uk_spp = SentencePieceProcessor.from_protobuf((FIX / "uk_sp_model.bin").read_bytes())
fr_spp = SentencePieceProcessor.from_protobuf((FIX / "fr_sp_model.bin").read_bytes())

assert uk_spp.bos_id() == 1 and uk_spp.eos_id() == 2 and uk_spp.unk_id() == 0
assert fr_spp.bos_id() == 1 and fr_spp.eos_id() == 2 and fr_spp.unk_id() == 0


def xlmr_map(id_):
    if id_ == 0:  # spp unk
        return 3
    elif id_ == 1:  # spp bos
        return 0
    elif id_ == 2:  # spp eos
        return 2
    return id_ + 1


def camembert_map(id_):
    if id_ == 0:
        return 3
    return id_ + 4


# ------------------------------------------------- piece-id parity cases
CASE_TEXTS = [
    "hello world",
    "привіт",
    "світ",
    "смаколик",
    "привіт Світ",
    "Слава Україні!",
    "  spaces  before",
    "leading",
    "trailing   ",
    "tab\tand\nnewline",
    "  \t  \n mixed ws ",
    "emoji \U0001F600 done",
    "🇺🇦 flag",
    "🚀🚀🚀",
    "中文文本测试",
    "日本語のテキスト",
    "한국어 텍스트",
    "العربية نص",
    "עברית טקסט",
    "हिन्दी पाठ",
    "ไทย ข้อความ",
    "Ελληνικά κείμενο",
    "русский текст",
    "don't can't won't",
    "naïve café résumé",
    "ẞ capital sharp s",
    "ß lower",
    "\u00A0nbsp run",
    "Ⅷ roman numeral",
    "¼ ½ ¾ fractions",
    "ﬁ ligature ﬂ second",
    "ｆｕｌｌwidth ＡＢＣ",
    "³ superscript x²",
    "",
    "a",
    "!",
    "42,000.50",
    "3.14159265358979",
    "foo.bar@example.com",
    "https://example.com/x?q=1&y=2#frag",
    "Іван Франко — Львів",
    "Київ — столиця України",
    "цемент-бетон-залізо",
    "«Лексема в лапках»",
    "«" + "дуже" * 40 + " довге слово",
    "a" * 120,
    "Це тест\u200bнульової ширини",
    " combin\u00A0ing \u0301 accents",
    "ＴＥＳＴ ㍿ ㈱",
    "га гґ гь",
    "\ufeffBOM",
    "test\u2028LS\u2029PS",
    "multi  one  two  three",
    "word-with-dashes",
    "(parenthetical)",
    "«nested «quotes» inside»",
    "5 + 5 = 10",
    "∑∫≈√ math",
    "𝔄𝔯𝔟𝔢𝔦𝔱 fraktur",
    "色は匂へど 散りぬるを",
    "Він сказав: «Привіт, Світе!»",
    "trailing space ",
    "double  space",
    "UPPER lower MiXeD",
    "спам-спам-спам",
    "e\u0301 combining acute",
    "№ 1234",
    "§234 §",
    "email+tag@sub.domain.co",
    "﷽ ligature arabic",
    "x‌y zwj",
    "🧑‍🚀 astronaut zwj",
    "b\u0300a\u0302d combining",
    "\u0400..unicode block",
    "Ｇｒｕｓｅｌ! ｆｕｌｌ",
    " ABC ",
]

uk_entries = []
for text in CASE_TEXTS:
    ids = uk_spp.encode_as_ids(text)
    pieces = uk_spp.encode_as_pieces(text)
    assert len(ids) == len(pieces)
    uk_entries.append(
        {
            "text": text,
            "spp_ids": ids,
            "spp_pieces": pieces,
            "xlmr_ids": [xlmr_map(i) for i in ids],
        }
    )
srsly.write_json(FIX / "xlmr_piece_cases.json", {"cases": uk_entries, "bos": 1, "eos": 2, "unk": 0})

fr_texts = [
    "bonjour le monde",
    "C'est-à-dire l'été à Paris",
    "  espaces  doubles  ",
    "emoji 😀 prêt",
    "中文 texte",
    "naïve café",
    "Ⅷ ¼ ﬁ",
    "ｆｕｌｌwidth",
    "",
    "l'éléphant d'Afrique",
    "autoroute A7 — Lyon",
    "tab\tretour\nligne",
    "«guillemets français»",
    "42,50 €",
    "presqu'île",
    "plus-minus ±3%",
]
fr_entries = []
for text in fr_texts:
    ids = fr_spp.encode_as_ids(text)
    pieces = fr_spp.encode_as_pieces(text)
    fr_entries.append(
        {
            "text": text,
            "spp_ids": ids,
            "spp_pieces": pieces,
            "camembert_ids": [camembert_map(i) for i in ids],
        }
    )
srsly.write_json(FIX / "camembert_piece_cases.json", {"cases": fr_entries, "bos": 1, "eos": 2, "unk": 0})
print(f"piece cases: uk={len(uk_entries)} fr={len(fr_entries)}")

# ------------------------------------------------- pipeline docs (uk model)
nlp = spacy.load(UK, exclude=["lemmatizer"])  # pymorphy3 dep not needed for trf parity
trf = nlp.get_pipe("transformer")
from thinc.api import reduce_mean
from thinc.types import Ragged as ThincRagged

pooler = reduce_mean()

DOCS = [
    "Привіт, Світе! Це тест трансформера.",
    "Apple наймає у Лондоні. Тім Кук — генеральний директор.",
    "Email: foo.bar@example.com, сайт https://example.com/x",
    "Перший абзац.\n\nДругий абзац після двох переносів.",
    "naïve café résumé — 42 000 одиниць (±3%) 😀 中文",
    "Київ — столиця України, найбільше місто країни. " * 12,
]
doc_entries = []
for di, text in enumerate(DOCS):
    doc = nlp.make_doc(text)
    preds = trf.predict([doc])
    trf.set_annotations([doc], preds)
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
    # piece ids incl bos/eos, post xlmr_adapter: invoke the chain node directly
    piece_node = [n for n in trf.model.walk() if n.name == "sentencepiece_encoder>>xlmr_adapter"][0]
    ragged_ids, _ = piece_node([doc], is_train=False)
    ids = numpy.asarray(ragged_ids[0].dataXd, dtype=numpy.int64).tolist()
    lens = numpy.asarray(ragged_ids[0].lengths, dtype=numpy.int64).tolist()
    name = f"doc{di}"
    numpy.save(FIX / f"xlmr_pipeline_{name}_hidden.npy", data)
    numpy.save(FIX / f"xlmr_pipeline_{name}_tokvecs.npy", tokvecs)
    doc_entries.append(
        {
            "name": name,
            "text": text,
            "tokens": tokens,
            "piece_ids": ids,
            "lengths_with_markers": lens,
            "token_lengths": lengths.tolist(),
            "hidden_file": f"xlmr_pipeline_{name}_hidden.npy",
            "tokvecs_file": f"xlmr_pipeline_{name}_tokvecs.npy",
            "n_tokens": len(doc),
        }
    )
    print(f"doc{di}: tokens={len(doc)} pieces={len(ids)} lens={lens[:8]}...")
srsly.write_json(FIX / "xlmr_pipeline_docs.json", {"docs": doc_entries})

# ------------------------------------------------- encoder cases (uk weights)
blob = srsly.msgpack_loads((UK / "transformer/model").read_bytes())
shim = srsly.msgpack_loads(blob["shims"][8][0])
state = torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)
VOCAB = int(state["curated_encoder.embeddings.inner.word_embeddings.weight"].shape[0])
cfg = RobertaConfig(
    embedding_width=768,
    hidden_width=768,
    intermediate_width=3072,
    num_attention_heads=12,
    num_hidden_layers=12,
    attention_probs_dropout_prob=0.1,
    hidden_dropout_prob=0.1,
    hidden_act="gelu",
    vocab_size=VOCAB,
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
print("uk encoder vocab:", VOCAB)


def last_hidden(encoder, ids_rows, pad=1):
    maxlen = max(len(r) for r in ids_rows)
    batch = numpy.full((len(ids_rows), maxlen), pad, dtype="int64")
    for i, r in enumerate(ids_rows):
        batch[i, : len(r)] = r
    out = encoder(torch.from_numpy(batch), None, None)
    return out.all_outputs[-1].numpy()


cases = []


def add_case(name, ids_rows):
    out = last_hidden(enc, ids_rows)
    srsly.write_json(FIX / f"xlmr_encoder_{name}_ids.json", {"ids": ids_rows, "out_file": f"xlmr_encoder_{name}_out.npy"})
    numpy.save(FIX / f"xlmr_encoder_{name}_out.npy", out)
    cases.append({"name": name, "rows": len(ids_rows), "maxlen": max(len(r) for r in ids_rows)})


# realistic post-adapter ids from the docs above (0=bos, 2=eos)
doc0_ids = doc_entries[0]["piece_ids"]
add_case("tiny", [doc0_ids])
add_case("window3", [doc_entries[5]["piece_ids"][:216], doc0_ids, [0] + doc0_ids[1:-1][:30] + [2]])
add_case("padded", [doc_entries[5]["piece_ids"][:216], doc0_ids + [1] * (216 - len(doc0_ids)), [0, 9342, 2] + [1] * 213])
srsly.write_json(FIX / "xlmr_encoder_cases.json", {"cases": cases})

# ------------------------------------------------- tiny synthetic SP models
def put_varint(buf, v):
    while True:
        if v < 0x80:
            buf.append(v)
            return
        buf.append((v & 0x7F) | 0x80)
        v >>= 7


def pb_str(buf, fno, s):
    b = s.encode("utf-8")
    put_varint(buf, (fno << 3) | 2)
    put_varint(buf, len(b))
    buf.extend(b)


def pb_float(buf, fno, f):
    put_varint(buf, (fno << 3) | 5)
    buf.extend(struct.pack("<f", f))


def pb_varint_field(buf, fno, v):
    put_varint(buf, (fno << 3) | 0)
    put_varint(buf, v)


def pb_bytes_field(buf, fno, b):
    put_varint(buf, (fno << 3) | 2)
    put_varint(buf, len(b))
    buf.extend(b)


def build_sp_model(pieces, byte_fallback=False):
    """pieces: list of (piece, score, type). Returns serialized ModelProto."""
    buf = bytearray()
    for piece, score, typ in pieces:
        pbuf = bytearray()
        pb_str(pbuf, 1, piece)
        pb_float(pbuf, 2, score)
        if typ != 1:
            pb_varint_field(pbuf, 3, typ)
        pb_bytes_field(buf, 1, bytes(pbuf))
    trainer = bytearray()
    pb_varint_field(trainer, 3, 1)  # model_type UNIGRAM
    if byte_fallback:
        pb_varint_field(trainer, 35, 1)
    pb_bytes_field(buf, 2, bytes(trainer))
    norm = bytearray()
    pb_str(norm, 1, "identity")  # empty charsmap: identity normalization
    pb_bytes_field(norm, 2, b"")  # precompiled_charsmap empty
    pb_varint_field(norm, 3, 1)  # add_dummy_prefix
    pb_varint_field(norm, 4, 1)  # remove_extra_whitespaces
    pb_varint_field(norm, 5, 1)  # escape_whitespaces
    pb_bytes_field(buf, 3, bytes(norm))
    return bytes(buf)


def tiny_pieces():
    # tiny Ukrainian-ish unigram vocab; ids matter (piece order = id)
    vocab = [
        ("<unk>", 0.0, 2),
        ("<s>", 0.0, 3),
        ("</s>", 0.0, 3),
        ("▁привіт", -2.0, 1),
        ("▁світ", -2.5, 1),
        ("привіт", -3.0, 1),
        ("світ", -3.2, 1),
        ("▁прив", -3.5, 1),
        ("▁св", -3.6, 1),
        ("і", -4.0, 1),
        ("т", -4.1, 1),
        ("р", -4.2, 1),
        ("и", -4.3, 1),
        ("в", -4.4, 1),
        ("с", -4.5, 1),
        ("▁", -5.0, 1),
        ("▁так", -2.8, 1),
        ("так", -3.4, 1),
        ("▁також", -3.0, 1),
        ("о", -4.6, 1),
        ("ж", -4.7, 1),
        ("а", -4.8, 1),
        ("к", -4.9, 1),
        ("!", -5.2, 1),
        (".", -5.3, 1),
        ("▁тест", -2.9, 1),
        ("тест", -3.3, 1),
        ("е", -5.1, 1),
    ]
    return vocab


pieces = tiny_pieces()
# NOTE: C++ rejects duplicate pieces; our tiny builder must not produce them.
seen = set()
clean = []
for p in pieces:
    if p[0] in seen:
        continue
    seen.add(p[0])
    clean.append(p)
(FIX / "tiny_sp_model.bin").write_bytes(build_sp_model(clean, byte_fallback=False))

bf_pieces = list(clean) + [
    (f"<0x{i:02X}>", 0.0, 6) for i in range(256)
]
(FIX / "tiny_sp_bytefallback_model.bin").write_bytes(build_sp_model(bf_pieces, byte_fallback=True))

tiny_spp = SentencePieceProcessor.from_protobuf((FIX / "tiny_sp_model.bin").read_bytes())
tiny_bf_spp = SentencePieceProcessor.from_protobuf((FIX / "tiny_sp_bytefallback_model.bin").read_bytes())
print("tiny vocab:", len(tiny_spp), "bos/eos/unk:", tiny_spp.bos_id(), tiny_spp.eos_id(), tiny_spp.unk_id())
print("tiny bf vocab:", len(tiny_bf_spp))

tiny_texts = [
    "привіт світ",
    "привіт, світ!",
    "привітпривіт",
    " також тест",
    "  привіт   світ  ",
    "так само",
    "прив",
    "св",
    "xyzzy",
    "привітʼ",
    "",
    " ",
    "  ",
    "TAB\tтут",
    "тест. ще тест!",
    "привіт 😀 світ",
    "😄😄",
]
tiny_cases = []
for text in tiny_texts:
    tiny_cases.append(
        {
            "text": text,
            "spp_ids": tiny_spp.encode_as_ids(text),
            "spp_pieces": tiny_spp.encode_as_pieces(text),
        }
    )
bf_cases = []
for text in tiny_texts + ["привітxyz", "middleATsign@", "тест中文"]:
    bf_cases.append(
        {
            "text": text,
            "spp_ids": tiny_bf_spp.encode_as_ids(text),
            "spp_pieces": tiny_bf_spp.encode_as_pieces(text),
        }
    )
srsly.write_json(
    FIX / "tiny_sp_meta.json",
    {
        "bos": 1,
        "eos": 2,
        "unk": 0,
        "vocab": {p: i for i, p in enumerate(p[0] for p in clean)},
        "byte_fallback_vocab": {p: i for i, p in enumerate(p[0] for p in bf_pieces)},
        "cases": tiny_cases,
        "byte_fallback_cases": bf_cases,
    },
)

# ------------------------------------------------- tiny XLM-R (synthetic weights)
TINY_VOCAB = len(clean) + 4  # fairseq offset: spp ids + 4/unk->3; +1 headroom
tiny_cfg = RobertaConfig(
    embedding_width=16,
    hidden_width=16,
    intermediate_width=32,
    num_attention_heads=2,
    num_hidden_layers=2,
    attention_probs_dropout_prob=0.0,
    hidden_dropout_prob=0.0,
    hidden_act="gelu",
    vocab_size=TINY_VOCAB,
    type_vocab_size=1,
    max_position_embeddings=40,
    model_max_length=32,
    layer_norm_eps=1e-5,
    padding_idx=1,
)
torch.manual_seed(42)
tiny = RobertaEncoder(tiny_cfg)
tiny.eval()

# doc: "привіт світ" -> tokens [привіт][світ] through the tiny SP + xlmr adapter
tok_texts = ["привіт", "світ"]
ids_rows = []
lens_rows = []
for text in ["привіт світ"]:
    doc_pieces = [tiny_spp.bos_id()]
    doc_lens = [1]
    for tok in tok_texts:
        p = tiny_spp.encode_as_ids(tok)
        doc_pieces.extend(p)
        doc_lens.append(len(p))
    doc_pieces.append(tiny_spp.eos_id())
    doc_lens.append(1)
    mapped = [xlmr_map(i) for i in doc_pieces]
    ids_rows.append(mapped)
    lens_rows.append(doc_lens)

tiny_out = last_hidden(tiny, ids_rows)
buf = io.BytesIO()
torch.save(tiny.state_dict(), buf)
(FIX / "tiny_xlmr_state.zip").write_bytes(buf.getvalue())
numpy.save(FIX / "tiny_xlmr_out.npy", tiny_out)
srsly.write_json(
    FIX / "tiny_xlmr_meta.json",
    {
        "ids": ids_rows,
        "lens": lens_rows,
        "vocab_size": TINY_VOCAB,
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
    FIX / "xlmr_parity_meta.json",
    {
        "python": {
            "spacy": spacy.__version__,
            "spacy_curated_transformers": md.version("spacy-curated-transformers"),
            "curated_transformers": md.version("curated-transformers"),
            "curated_tokenizers": md.version("curated-tokenizers"),
            "torch": md.version("torch"),
        },
        "uk_model": {
            "base": "ukr-models/xlm-roberta-base-uk",
            "vocab_size_hf": VOCAB,
            "spp_pieces": len(uk_spp),
            "stride": 168,
            "window": 216,
            "batch_size": 384,
            "adapter": "xlmr",
        },
    },
)

sizes = {p.name: p.stat().st_size for p in FIX.iterdir()}
for n, s in sorted(sizes.items()):
    print(f"{s:>10} {n}")
big = [n for n, s in sizes.items() if s > 2_000_000]
assert not big, f"fixture budget exceeded: {big}"
print("fixtures written OK")
