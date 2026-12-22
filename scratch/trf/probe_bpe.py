"""Sanity-probe BPE encode on the da/sl protos (C++ sentencepiece 0.1.96 core)."""
import sys
assert sys.version_info[:2] == (3, 12)
import importlib.metadata as md
assert md.version("curated-tokenizers") == "0.0.10"
from curated_tokenizers import SentencePieceProcessor

da = SentencePieceProcessor.from_protobuf(open("/tmp/da_core_news_trf_sp.proto", "rb").read())
sl = SentencePieceProcessor.from_protobuf(open("/tmp/sl_core_news_trf_sp.proto", "rb").read())
print("da:", len(da), da.bos_id(), da.eos_id(), da.unk_id(), da.pad_id())
print("sl:", len(sl), sl.bos_id(), sl.eos_id(), sl.unk_id(), sl.pad_id())

for name, spp in [("da", da), ("sl", sl)]:
    for t in ["hej med dig", "Jyllands-Posten", "særprægede åbningstider", "😀😀", "vandrerhjem",
              "Må jeg låne din bil?", "Kako si kaj delaš?", "čšž ČŠŽ", " prevedi to"]:
        ids = spp.encode_as_ids(t)
        pcs = spp.encode_as_pieces(t)
        print(f"{name} {t!r}: {pcs}")
    # control-piece literal in text
    print(name, "literal <s>:", spp.encode_as_pieces("a<s>b"))
    # unknown char runs
    print(name, "rare:", spp.encode_as_pieces("ᚠᚢᚦ"))
