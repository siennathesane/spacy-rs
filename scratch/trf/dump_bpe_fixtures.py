"""Dump Python ground-truth fixtures for the SentencePiece BPE port (da/sl).

Run with: .venv-trf/bin/python -I scratch/trf/dump_bpe_fixtures.py
(ground truth: the trf venv + installed da_core_news_trf / sl_core_news_trf
3.8.0 wheels; OMP_NUM_THREADS=1 for determinism)

Writes into crates/spacy-trf/tests/fixtures/:
  da_sp_model.bin / sl_sp_model.bin        (raw SentencePiece ModelProto, BPE)
  da_piece_cases.json / sl_piece_cases.json (spp encode ground truth, 50+ cases
                                            + adapter-mapped ids)
  da_doc.json / sl_doc.json                (doc-encoding contract: tokens +
                                            `sentencepiece_encoder>>adapter`
                                            chain ids/lengths from the pipe)
  tiny_da_state.zip / tiny_sl_state.zip + bpe_parity_meta.json
                                           (zero-weights tiny encoders so the
                                           Rust pipe is constructible venv-free)
  tiny_sp_bpe_model.bin / tiny_sp_bpe_bytefallback_model.bin + tiny_sp_bpe_meta.json
                                           (synthetic BPE models, venv-free tests)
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
import struct
from pathlib import Path

import numpy
import srsly
import torch
from curated_tokenizers import SentencePieceProcessor
from curated_transformers.models.roberta import RobertaEncoder, RobertaConfig

FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")
SP = Path("/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages")
torch.set_grad_enabled(False)

WHEELS = {
    "da": ("da_core_news_trf", "xlmr"),
    "sl": ("sl_core_news_trf", "camembert"),
}


def xlmr_map(id_):
    if id_ == 0:
        return 3
    if id_ == 1:
        return 0
    if id_ == 2:
        return 2
    return id_ + 1


def camembert_map(id_):
    return 3 if id_ == 0 else id_ + 4


ADAPTER_MAP = {"xlmr": xlmr_map, "camembert": camembert_map}

# ------------------------------------------------- differential piece cases
DA_TEXTS = [
    "hej med dig",
    "Jyllands-Posten",
    "særprægede åbningstider",
    "Københavns Lufthavn",
    "vandrerhjem",
    "arbejdsløshedsforsikring",
    "sygeplejerskeuddannelsen",
    "Må jeg låne din bil?",
    "smørrebrød med øl og akvavit",
    "pølsevogn",
    "hyggelig at se dig igen",
    "flødeis",
    "Århus",
    "blåbærsyltetøj",
    "højtværdiende indhold",
    "rødgrød med fløde",
    "græssets rødder",
    "sørgmodig",
    "tungsindigt skæbnesvanger",
    "Don't stop can't won't",
    "email+tag@sub.domain.co",
    "https://example.com/x?q=1&y=2#frag",
    "42,000.50",
    "3,14159265358979",
    "5 + 5 = 10",
    "Cyrano de Bergerac — en skuespil",
    "«danske anførselstegn»",
    "emoji 😀 done",
    "🇩🇰 flag",
    "🚀🚀🚀",
    "🧑‍🚀 astronaut zwj",
    "中文文本测试",
    "Ελληνικά κείμενο",
    "русский текст",
    "naïve café résumé",
    "ẞ capital sharp s",
    "ß lower",
    "\u00A0nbsp run",
    "Ⅷ roman numeral",
    "¼ ½ ¾ fractions",
    "ﬁ ligature ﬂ second",
    "ｆｕｌｌwidth ＡＢＣ",
    "³ superscript x²",
    "  spaces  before",
    "trailing   ",
    "tab\tand\nnewline",
    "  \t  \n mixed ws ",
    "",
    "a",
    "!",
    "ø",
    "Ærø",
    "a<s>b literal control",
    "ᚠᚦ runer",
    "test\u200bnull bredde",
    "e\u0301 combining acute",
    "combin\u00A0ing \u0301 accents",
    "Ｇｒｕｓｅｌ! ｆｕｌｌ",
    "word-with-dashes",
    "(parentetisk)",
    "UPPER lower MiXeD",
    "spam-spam-spam",
    "№ 1234",
    "§234 §",
    "∑∫≈√ math",
    "色は匂へど 散りぬるを",
    "a" * 120,
    "«" + "langt" * 30 + " ord",
]

SL_TEXTS = [
    "Kako si kaj delaš?",
    "čšž ČŠŽ",
    "Ljubljana",
    "zdravstveno zavarovanje",
    "prevozi čez Slovenijo",
    "razprava o vremenu",
    "pretejeno dolga beseda ne obstaja",
    "presineknjžnica",
    "Hvala lepa, ne zamora",
    "čebelarsko društvo",
    "križanke",
    "očiček",
    "ščit",
    "živali",
    "nočitev z zajtrkom",
    "glavni grad/",
    "danes je resnica na svetu",
    "prečudoviti量身",
    "vETERINARSKA",
    "daj mi to",
    "nič novega",
    "v Ljubljani",
    "Don't stop can't won't",
    "email+tag@sub.domain.co",
    "42,000.50",
    "«slovenski narekovaji»",
    "emoji 😀 done",
    "🇸🇮 flag",
    "🚀🚀🚀",
    "中文文本测试",
    "Ελληνικά κείμενο",
    "русский текст",
    "naïve café résumé",
    "\u00A0nbsp run",
    "Ⅷ roman numeral",
    "¼ ½ ¾ fractions",
    "ﬁ ligature ﬂ second",
    "ｆｕｌｌwidth ＡＢＣ",
    "  spaces  before",
    "tab\tand\nnewline",
    "",
    "a",
    "č",
    "ž",
    "a<s>b literal control",
    "ᚠᚦ runer",
    "test\u200bnull širina",
    "c\u0301 combining acute",
    "Ｇｒｕｓｅｌ! ｆｕｌｌ",
    "word-with-dashes",
    "(parenthetical)",
    "UPPER lower MiXeD",
    "številke-številke",
    "№ 1234",
    "∑∫≈√ math",
    "色は匂へど 散りぬるを",
    "a" * 120,
    "«" + "dolgo" * 30 + " beseda",
]

for tag, (wheel, adapter) in WHEELS.items():
    pkg = SP / wheel / (wheel + "-3.8.0")
    proto = (pkg / "transformer/model").read_bytes()
    # extract sentencepiece_processor attr from the msgpack blob
    blob = srsly.msgpack_loads(proto)
    raw = None
    for node, attrs in zip(blob["nodes"], blob["attrs"]):
        if node.get("name") == "sentencepiece_encoder":
            raw = attrs["sentencepiece_processor"]
    assert raw is not None
    (FIX / f"{tag}_sp_model.bin").write_bytes(raw)

    spp = SentencePieceProcessor.from_protobuf(raw)
    assert spp.unk_id() == 0 and spp.bos_id() == 1 and spp.eos_id() == 2 and spp.pad_id() == -1
    amap = ADAPTER_MAP[adapter]
    entries = []
    for text in (DA_TEXTS if tag == "da" else SL_TEXTS):
        ids = spp.encode_as_ids(text)
        pieces = spp.encode_as_pieces(text)
        assert len(ids) == len(pieces)
        entries.append(
            {
                "text": text,
                "spp_ids": ids,
                "spp_pieces": pieces,
                f"{adapter}_ids": [amap(i) for i in ids],
            }
        )
    srsly.write_json(
        FIX / f"{tag}_piece_cases.json",
        {"cases": entries, "bos": 1, "eos": 2, "unk": 0, "pad": -1, "adapter": adapter},
    )
    print(f"{tag}: {len(entries)} cases, vocab {len(spp)}")

# ------------------------------------------------- doc-encoding contract docs
DOCS = {
    "da": [
        "Jyllands-Posten trykker sagen. Må jeg låne din bil?",
        "Københavns Lufthavn  \n har 42,000 rejsende (±3%) 😀 hver dag.",
        "arbejdsløshedsforsikring er vigtigt; sygeplejerskeuddannelsen også!",
    ],
    "sl": [
        "Kako si kaj delaš? Hvala lepa, ne zamora.",
        "Ljubljana ima 295.000 prebivalcev (±3%) 😀 danes.",
        "čebelarsko društvo prireja med; presineknjžnica pa knjige!",
    ],
}

meta = {}
for tag, (wheel, adapter) in WHEELS.items():
    pkg = SP / wheel / (wheel + "-3.8.0")
    nlp = spacy.load(pkg, exclude=["lemmatizer"])
    trf = nlp.get_pipe("transformer")
    piece_node = [n for n in trf.model.walk() if n.name == f"sentencepiece_encoder>>{adapter}_adapter"][0]
    stride = window = batch = None
    for n in trf.model.walk():
        if n.name == "with_strided_spans":
            stride, window, batch = n.attrs["stride"], n.attrs["window"], n.attrs["batch_size"]
    doc_entries = []
    for di, text in enumerate(DOCS[tag]):
        doc = nlp.make_doc(text)
        ragged_ids, _ = piece_node([doc], is_train=False)
        ids = numpy.asarray(ragged_ids[0].dataXd, dtype=numpy.int64).tolist()
        lens = numpy.asarray(ragged_ids[0].lengths, dtype=numpy.int64).tolist()
        tokens = []
        prev_ws = ""
        for tok in doc:
            tokens.append({"text": tok.text, "is_space": bool(tok.is_space), "prev_ws": prev_ws})
            prev_ws = tok.whitespace_
        doc_entries.append(
            {
                "name": f"doc{di}",
                "text": text,
                "tokens": tokens,
                "piece_ids": ids,
                "lengths_with_markers": lens,
                "n_tokens": len(doc),
            }
        )
        print(f"{tag} doc{di}: tokens={len(doc)} ids={len(ids)}")
    srsly.write_json(
        FIX / f"{tag}_doc.json",
        {
            "adapter": adapter,
            "stride": stride,
            "window": window,
            "batch_size": batch,
            "docs": doc_entries,
        },
    )
    meta[tag] = {"wheel": wheel, "adapter": adapter, "stride": stride, "window": window, "batch_size": batch}
    # free the big pipes before building tiny encoders
    del nlp, trf

# ------------------------------------------------- tiny zero-weight encoders
# Enough vocab headroom for the adapter-mapped da/sl ids; all weights zeroed
# so the zip stays tiny (the Rust tests only construct the pipe for
# `encode_pieces` — the forward is never run on these ids).
TINY_CFG = dict(
    embedding_width=16,
    hidden_width=16,
    intermediate_width=32,
    num_attention_heads=2,
    num_hidden_layers=2,
    attention_probs_dropout_prob=0.0,
    hidden_dropout_prob=0.0,
    hidden_act="gelu",
    type_vocab_size=1,
    max_position_embeddings=64,
    model_max_length=32,
    layer_norm_eps=1e-5,
    padding_idx=1,
)
for tag, vocab_size in [("da", 50004), ("sl", 32004)]:
    cfg = RobertaConfig(vocab_size=vocab_size, **TINY_CFG)
    enc = RobertaEncoder(cfg)
    enc.eval()
    for p in enc.parameters():
        p.zero_()
    buf = io.BytesIO()
    torch.save(enc.state_dict(), buf)
    # torch.save stores entries uncompressed; deflate the zeros for the
    # fixture budget (both readers — torch.load and the Rust zip crate —
    # accept deflate).
    import zipfile

    comp = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as src, zipfile.ZipFile(
        comp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as dst:
        for info in src.infolist():
            dst.writestr(info.filename, src.read(info.filename))
    (FIX / f"tiny_{tag}_state.zip").write_bytes(comp.getvalue())
    # sanity: torch can still load the recompressed archive
    torch.load(io.BytesIO(comp.getvalue()), map_location="cpu", weights_only=True)
    meta[tag]["tiny_state"] = f"tiny_{tag}_state.zip"
    meta[tag]["tiny_vocab_size"] = vocab_size
    meta[tag]["tiny_config"] = {
        **TINY_CFG,
        "hidden_act": "gelu",
        "vocab_size": vocab_size,
    }
    print(f"tiny {tag} state: {buf.getbuffer().nbytes} raw")

# ------------------------------------------------- tiny synthetic BPE models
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


def build_sp_model(pieces, model_type=1, byte_fallback=False):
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
    pb_varint_field(trainer, 3, model_type)
    if byte_fallback:
        pb_varint_field(trainer, 35, 1)
    pb_bytes_field(buf, 2, bytes(trainer))
    norm = bytearray()
    pb_str(norm, 1, "identity")  # empty charsmap: identity normalization
    pb_bytes_field(norm, 2, b"")
    pb_varint_field(norm, 3, 1)  # add_dummy_prefix
    pb_varint_field(norm, 4, 1)  # remove_extra_whitespaces
    pb_varint_field(norm, 5, 1)  # escape_whitespaces
    pb_bytes_field(buf, 3, bytes(norm))
    return bytes(buf)


# Merge-order vocab (score = -rank); duplicate -7.0 exercises the
# SymbolPairComparator left-index tie-break. XY is a frozen user-defined
# symbol, zz a UNUSED piece (resegmentation).
bpe_pieces = [
    ("<unk>", 0.0, 2),
    ("<s>", 0.0, 3),
    ("</s>", 0.0, 3),
    ("a", -0.0, 1),
    ("b", -1.0, 1),
    ("c", -2.0, 1),
    ("\u2581", -3.0, 1),
    ("d", -4.0, 1),
    ("z", -5.0, 1),
    ("XY", -6.0, 4),
    ("ab", -7.0, 1),
    ("ba", -7.0, 1),
    ("abc", -8.0, 1),
    ("\u2581abc", -9.0, 1),
    ("aba", -10.0, 1),
    ("zz", -11.0, 5),
]
seen = set()
clean = []
for p in bpe_pieces:
    assert p[0] not in seen
    seen.add(p[0])
    clean.append(p)
(FIX / "tiny_sp_bpe_model.bin").write_bytes(build_sp_model(clean, model_type=2))
bf_pieces = list(clean) + [(f"<0x{i:02X}>", 0.0, 6) for i in range(256)]
(FIX / "tiny_sp_bpe_bytefallback_model.bin").write_bytes(
    build_sp_model(bf_pieces, model_type=2, byte_fallback=True)
)

tiny_spp = SentencePieceProcessor.from_protobuf((FIX / "tiny_sp_bpe_model.bin").read_bytes())
tiny_bf_spp = SentencePieceProcessor.from_protobuf(
    (FIX / "tiny_sp_bpe_bytefallback_model.bin").read_bytes()
)
assert tiny_spp.bos_id() == 1 and tiny_spp.eos_id() == 2 and tiny_spp.unk_id() == 0

TINY_TEXTS = [
    "",
    "abab",
    "ba",
    "abc",
    "\u2581abc",
    "XYab",
    "XYzzXY",
    "azz a",
    "zzzz",
    "ab ba",
    "a<s>b",
    "dab",
    "\u2581",
    "  leading spaces",
    "dd zz dd",
    "XY XY",
    "aba ba ab",
    "x\uFFFDz",
    "\U0001F600",
    "a" * 40,
    "abab" * 8,
]
tiny_cases = []
for text in TINY_TEXTS:
    tiny_cases.append(
        {
            "text": text,
            "spp_ids": tiny_spp.encode_as_ids(text),
            "spp_pieces": tiny_spp.encode_as_pieces(text),
        }
    )
bf_cases = []
for text in TINY_TEXTS + ["x\uFFFDz", "\uFFFD\uFFFD\uFFFD", "abc\u4e2d"]:
    bf_cases.append(
        {
            "text": text,
            "spp_ids": tiny_bf_spp.encode_as_ids(text),
            "spp_pieces": tiny_bf_spp.encode_as_pieces(text),
        }
    )
srsly.write_json(
    FIX / "tiny_sp_bpe_meta.json",
    {
        "bos": 1,
        "eos": 2,
        "unk": 0,
        "pad": -1,
        "vocab": {p: i for i, p in enumerate(p[0] for p in clean)},
        "byte_fallback_vocab": {p: i for i, p in enumerate(p[0] for p in bf_pieces)},
        "cases": tiny_cases,
        "byte_fallback_cases": bf_cases,
    },
)
print(f"tiny bpe cases: {len(tiny_cases)} bf cases: {len(bf_cases)}")

# ------------------------------------------------- parity meta + size budget
srsly.write_json(FIX / "bpe_parity_meta.json", {"python": {
    "spacy": spacy.__version__,
    "spacy_curated_transformers": md.version("spacy-curated-transformers"),
    "curated_transformers": md.version("curated-transformers"),
    "curated_tokenizers": md.version("curated-tokenizers"),
    "torch": md.version("torch"),
}, "wheels": meta})

sizes = {p.name: p.stat().st_size for p in FIX.iterdir()}
big = [n for n, s in sizes.items() if s > 2_000_000]
assert not big, f"fixture budget exceeded: {big}"
new = [n for n in sizes if n.startswith(("da_", "sl_", "tiny_sp_bpe", "tiny_da_", "tiny_sl_", "bpe_"))]
for n in sorted(new):
    print(f"{sizes[n]:>10} {n}")
print("bpe fixtures written OK")
