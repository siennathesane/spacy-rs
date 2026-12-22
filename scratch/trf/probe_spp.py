"""Probe curated_tokenizers.SentencePieceProcessor behavior on the uk model.

Run: .venv-trf/bin/python -I scratch/trf/probe_spp.py
"""
import importlib.metadata as md
import sys

assert md.version("curated-tokenizers") == "0.0.10", md.version("curated-tokenizers")
from curated_tokenizers import SentencePieceProcessor

PROTO = "/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures/uk_sp_model.bin"
spp = SentencePieceProcessor.from_protobuf(open(PROTO, "rb").read())
print("len(vocab):", len(spp))
print("bos_id:", spp.bos_id(), "eos_id:", spp.eos_id(), "unk_id:", spp.unk_id(), "pad_id:", spp.pad_id())
print("piece_to_id('<unk>'):", spp.piece_to_id("<unk>"))
print("id_to_piece(0..5):", [spp.id_to_piece(i) for i in range(6)])
print("id_to_piece(31271):", spp.id_to_piece(31271))

cases = [
    "hello world",
    "привіт Світ",
    "  spaces  before",
    "tab\tand\nnewline",
    "emoji \U0001F600 done",
    "中文文本测试",
    "don't can't",
    "naïve café",
    "ẞ capital",
    "\u00A0nbsp",
    "Ⅷ roman",
    "¼ fraction",
    "ﬁ ligature",
    "ｆｕｌｌwidth",
    "",
    "a",
    "!",
    "³ superscript",
    "ＡＢＣ",
    "mixed цей text 中文",
]
for c in cases:
    ids = spp.encode_as_ids(c)
    pieces = spp.encode_as_pieces(c)
    print(f"{c!r} -> {ids} {pieces}")

# unknown character (rare emoji beyond vocab?) and chars not in vocab
rare = "ꙮ"
print(f"rare {rare!r} ->", spp.encode_as_ids(rare), spp.encode_as_pieces(rare))
