import sys
assert sys.version_info[:2] == (3, 12)
from curated_tokenizers import SentencePieceProcessor
da = SentencePieceProcessor.from_protobuf(open("/tmp/da_core_news_trf_sp.proto", "rb").read())
sl = SentencePieceProcessor.from_protobuf(open("/tmp/sl_core_news_trf_sp.proto", "rb").read())
for name, spp in [("da", da), ("sl", sl)]:
    print(name, {c: spp.piece_to_id(c) for c in ["<", "s", ">", "b", "▁", "ᚠ", "ᚢ", "ᚦ", "😀", "☕", "β"]})
    print(name, "ids 'a<s>b':", spp.encode_as_ids("a<s>b"), "rune:", spp.encode_as_ids("ᚠᚢᚦ"))
