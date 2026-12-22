"""Dump Python ground-truth fixtures for the WordPiece (BERT) port.

Run with: .venv-trf/bin/python -I scratch/trf/dump_wordpiece_fixtures.py
(ground truth: the trf venv + the installed zh_core_web_trf /
de_dep_news_trf 3.8.0 wheels; recreate venv per dissect_wordpiece_blob.py
docstring)

Writes into crates/spacy-trf/tests/fixtures/:
  zh_wp_vocab.txt / de_wp_vocab.txt         raw newline-joined vocab payloads
  zh_wp_piece_cases.json / de_wp_piece_cases.json
      raw curated_tokenizers.WordPieceProcessor.encode ground truth
      (ids incl -1 unk, pieces incl null)
  bert_pipeline_docs.json + bert_pipeline_<tag>_docN_{hidden,tokvecs}.npy
      full doc encoding through the REAL zh/de wheels (wordpiece_encoder node
      ids/lens + trf_data last hidden + reduce_mean tokvecs)
  bert_encoder_cases.json + bert_encoder_<name>_{ids.json,out.npy}
      REAL zh BERT (12-layer bert-base-chinese) encoder forward, padded batch
  tiny_bert_state.zip / tiny_bert_meta.json / tiny_bert_out.npy
      2-layer synthetic BERT encoder forward (torch, seed 42)
  bert_wp_meta.json
"""
import io
import os
import zipfile

os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path

import numpy
import srsly
import torch

assert sys.version_info[:2] == (3, 12), sys.version_info
import importlib.metadata as md

assert md.version("spacy-curated-transformers") == "0.3.1", md.version(
    "spacy-curated-transformers"
)
assert md.version("curated-transformers") == "0.1.1", md.version("curated-transformers")
assert md.version("curated-tokenizers") == "0.0.10", md.version("curated-tokenizers")
assert md.version("torch") == "2.9.1", md.version("torch")
import spacy

assert spacy.__version__ == "3.8.21", spacy.__version__

from curated_transformers.models.bert import BertConfig, BertEncoder
from curated_tokenizers import WordPieceProcessor

FIX = Path("/Users/sienna/Development/spacy-rs/crates/spacy-trf/tests/fixtures")
FIX.mkdir(parents=True, exist_ok=True)
VENV = Path(
    "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages"
)
ZH = VENV / "zh_core_web_trf/zh_core_web_trf-3.8.0"
DE = VENV / "de_dep_news_trf/de_dep_news_trf-3.8.0"
torch.set_grad_enabled(False)

from thinc.api import reduce_mean
from thinc.types import Ragged as ThincRagged

pooler = reduce_mean()

WHEELS = {"zh": ZH, "de": DE}
meta = {}

# ------------------------------------------------- vocab payloads + piece cases
ZH_CASES = [
    "Hello 世界!",
    "中文文本测试",
    "你好，世界！",
    "北京是中国的首都。",
    "机器学习改变了世界",
    "今天天气怎么样？",
    "他说的确有道理",
    "人工智能与自然语言处理",
    "１２３４５",
    "ＡＢＣＤＥ",
    "㊀㊁㊂",
    "‹quotes›",
    "«引用»",
    "数字123与中文mixed",
    "全角空格　テスト",
    "日本語のテキスト",
    "한국어 텍스트",
    "Emoji 😀 test",
    "🚀🚀🚀",
    "🇨🇳 旗帜",
    "🧑‍🚀 宇航员",
    "naïve café",
    "Donaudampfschifffahrt",
    "Email: foo.bar@example.com",
    "https://example.com/x?q=1",
    "42,000.50",
    "3.14159265358979",
    "5 + 5 = 10",
    "№ 1234",
    "§234 §",
    "don't can't",
    "(parenthetical)",
    "word-with-dashes",
    "UPPER lower MiXeD",
    "　",
    "",
    "a",
    "!",
    "。",
    "，",
    "？",
    "！",
    "：",
    "；",
    "……",
    "——",
    "《书名》",
    "【方括号】",
    "一",
    "亍",
    "龥",
    "𠮷",
    "表意文字𠮷",
    "e\u0301 combining acute",
    " combin\u00A0ing",
    "Ｇｒｕｓｅｌ! ｆｕｌｌ",
    "∑∫≈√ math",
    "Ⅷ ¼ ﬁ",
    "色は匂へど 散りぬるを",
    "中文ChineseEnglish中文",
    "ABC" * 60,
]

DE_CASES = [
    "AWO-Mitarbeiter",
    "Donaudampfschifffahrt",
    "Donaudampfschifffahrtsgesellschaft",
    "Rindfleischetikettierungsüberwachungsaufgabenübertragungsgesetz",
    "Straßenverkehrs-Zulassungs-Ordnung",
    "Arbeitsunfähigkeitsbescheinigung",
    "Grundstücksverkehrsgenehmigungszuständigkeitsübertragungsverordnung",
    "Nahrungsmittelunverträglichkeit",
    "Kraftfahrzeug-Haftpflichtversicherung",
    "Datenschutz-Grundverordnung",
    "Bundesautobahn",
    "Süßigkeiten",
    "Übermütige Üfte",
    "ÄÖÜäöüß",
    "_fußball_EM_2006",
    "hello world",
    "Email: foo.bar@example.com",
    "https://example.com/x?q=1",
    "42,000.50",
    "3.14159265358979",
    "5 + 5 = 10",
    "№ 1234",
    "§234 §",
    "don't can't",
    "(parenthetical)",
    "word-with-dashes",
    "UPPER lower MiXeD",
    "",
    "a",
    "!",
    "😀",
    "😀x",
    "🚀🚀🚀",
    "🧑‍🚀 Astronaut",
    "中文 in German text",
    "日本語のテキスト",
    "naïve café résumé",
    "Ｇｒｕｓｅｌ! ｆｕｌｌ",
    "Ⅷ ¼ ﬁ",
    "„Deutsche Anführungszeichen“",
    "»Französische«",
    "e\u0301 combining acute",
    " combin\u00A0ing",
    "∑∫≈√ math",
    "Der 3. Oktober ist der Tag der Deutschen Einheit.",
    "x‌y zwj",
    "\ufeffBOM",
    "test\u2028LS\u2029PS",
    "ABC" * 60,
]

for tag, model_dir, cases in (("zh", ZH, ZH_CASES), ("de", DE, DE_CASES)):
    blob = srsly.msgpack_loads((model_dir / "transformer/model").read_bytes())
    names = [n["name"] for n in blob["nodes"]]
    assert names == [
        "transformer_model",
        "with_non_ws_tokens",
        "wordpiece_encoder>>with_strided_spans>>remove_bos_eos",
        "wordpiece_encoder",
        "with_strided_spans",
        "remove_bos_eos",
        "pytorch",
    ], names
    wp_attrs = blob["attrs"][3]
    vocab_bytes = wp_attrs["wordpiece_processor"]
    vocab = vocab_bytes.decode("utf8").split("\n")
    (FIX / f"{tag}_wp_vocab.txt").write_bytes(vocab_bytes)
    wpp = WordPieceProcessor(vocab)
    entries = []
    unk_count = 0
    for text in cases:
        ids, pieces = wpp.encode(text)
        assert len(ids) == len(pieces)
        unk_count += ids.count(-1)
        entries.append(
            {
                "text": text,
                "wp_ids": ids,
                "wp_pieces": [None if p is None else p for p in pieces],
            }
        )
    srsly.write_json(
        FIX / f"{tag}_wp_piece_cases.json", {"cases": entries, "vocab_len": len(vocab)}
    )
    lowered = {a: srsly.msgpack_loads(wp_attrs[a]) for a in ("lowercase", "strip_accents")}
    specials = {
        piece: vocab.index(piece)
        for piece in ("[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]")
        if piece in vocab
    }
    sp = blob["attrs"][4]
    stride = srsly.msgpack_loads(sp["stride"])
    window = srsly.msgpack_loads(sp["window"])
    batch_size = srsly.msgpack_loads(sp["batch_size"])
    meta[tag] = {
        "vocab_len": len(vocab),
        "specials": specials,
        "unk_piece": srsly.msgpack_loads(wp_attrs["unk_piece"]),
        "bos_piece": srsly.msgpack_loads(wp_attrs["bos_piece"]),
        "eos_piece": srsly.msgpack_loads(wp_attrs["eos_piece"]),
        "lowercase": lowered["lowercase"],
        "strip_accents": lowered["strip_accents"],
        "stride": stride,
        "window": window,
        "batch_size": batch_size,
        "unk_piece_cases": unk_count,
    }
    print(f"{tag}: vocab={len(vocab)} specials={specials} unk-cases={unk_count}")

# ------------------------------------------------- pipeline docs (real wheels)
DOCS = {
    "zh": [
        "你好，世界！这是 transformer 的测试。",
        "北京是中国的首都，人口超过两千万人。",
        "Email: foo.bar@example.com，网址 https://example.com/x",
        "第一段。\n\n两个换行后的第二段。",
        "机器学习 改变 世界 😀 中文 English 42,000 (±3%)。",
        "人工智能正在改变世界，它影响生活的方方面面。 " * 6,
    ],
    "de": [
        "Hallo Welt! Dies ist ein Transformer-Test.",
        "Der AWO-Mitarbeiter fährt die Donau entlang nach Ulm.",
        "Email: foo.bar@example.com, Website https://example.com/x",
        "Erster Absatz.\n\nZweiter Absatz nach zwei Zeilenumbrüchen.",
        "Maschinelles Lernen verändert die Welt 😀 中文 42,000 (±3%) €.",
        "Die Grundstücksverkehrsgenehmigungszuständigkeitsübertragungsverordnung "
        "ist ein berühmtes Beispiel für besonders lange deutsche Komposita. " * 4,
    ],
}
doc_meta = {}
for tag, model_dir in WHEELS.items():
    nlp = spacy.load(model_dir, exclude=["tagger", "parser", "morphologizer", "lemmatizer", "ner", "attribute_ruler"])
    trf = nlp.get_pipe("transformer")
    entries = []
    for di, text in enumerate(DOCS[tag]):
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
        # piece ids incl [CLS]/[SEP] from the piece-encoder node
        wp_node = [n for n in trf.model.walk() if n.name == "wordpiece_encoder"][0]
        ragged = wp_node.predict([doc])[0]
        ids = numpy.asarray(ragged.dataXd, dtype=numpy.int64).tolist()
        lens = numpy.asarray(ragged.lengths, dtype=numpy.int64).tolist()
        name = f"{tag}_doc{di}"
        numpy.save(FIX / f"bert_pipeline_{name}_hidden.npy", data)
        numpy.save(FIX / f"bert_pipeline_{name}_tokvecs.npy", tokvecs)
        entries.append(
            {
                "name": name,
                "text": text,
                "tokens": tokens,
                "piece_ids": ids,
                "lengths_with_markers": lens,
                "token_lengths": lengths.tolist(),
                "hidden_file": f"bert_pipeline_{name}_hidden.npy",
                "tokvecs_file": f"bert_pipeline_{name}_tokvecs.npy",
                "n_tokens": len(doc),
            }
        )
        print(f"{tag} doc{di}: tokens={len(doc)} pieces={len(ids)} lens={lens[:8]}...")
    doc_meta[tag] = entries
    del nlp, trf

srsly.write_json(FIX / "bert_pipeline_docs.json", {"docs": {k: v for k, v in doc_meta.items()}})

# ------------------------------------------------- real zh BERT encoder cases
blob = srsly.msgpack_loads((ZH / "transformer/model").read_bytes())
shim = srsly.msgpack_loads(blob["shims"][6][0])
state = torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)
keys = list(state.keys())
prefix = "curated_encoder."
VOCAB = int(state[f"{prefix}embeddings.word_embeddings.weight"].shape[0])
cfg = BertConfig(
    embedding_width=768,
    hidden_width=768,
    intermediate_width=3072,
    num_attention_heads=12,
    num_hidden_layers=12,
    attention_probs_dropout_prob=0.1,
    hidden_dropout_prob=0.1,
    hidden_act="gelu",
    vocab_size=VOCAB,
    type_vocab_size=2,
    max_position_embeddings=512,
    model_max_length=512,
    layer_norm_eps=0.0,
    padding_idx=0,
)
enc = BertEncoder(cfg)
enc.load_state_dict({k[len(prefix):]: v for k, v in state.items()})
enc.eval()
print("zh encoder vocab:", VOCAB)


def last_hidden(encoder, ids_rows, pad=0):
    maxlen = max(len(r) for r in ids_rows)
    batch = numpy.full((len(ids_rows), maxlen), pad, dtype="int64")
    for i, r in enumerate(ids_rows):
        batch[i, : len(r)] = r
    out = encoder(torch.from_numpy(batch), None, None)
    return out.all_outputs[-1].numpy()


def add_case(name, ids_rows):
    out = last_hidden(enc, ids_rows)
    srsly.write_json(
        FIX / f"bert_encoder_{name}_ids.json",
        {"ids": ids_rows, "out_file": f"bert_encoder_{name}_out.npy"},
    )
    numpy.save(FIX / f"bert_encoder_{name}_out.npy", out)
    print(f"encoder case {name}: rows={len(ids_rows)} maxlen={max(len(r) for r in ids_rows)} out={out.shape}")


zh_docs = doc_meta["zh"]
add_case("tiny", [zh_docs[0]["piece_ids"]])
add_case(
    "padded",
    [
        zh_docs[5]["piece_ids"][:208],
        zh_docs[0]["piece_ids"] + [0] * (208 - len(zh_docs[0]["piece_ids"])),
        [101, 100, 102] + [0] * 205,
    ],
)

# ------------------------------------------------- tiny synthetic BERT forward
TINY_VOCAB = 64
tiny_cfg = BertConfig(
    embedding_width=16,
    hidden_width=16,
    intermediate_width=32,
    num_attention_heads=2,
    num_hidden_layers=2,
    attention_probs_dropout_prob=0.0,
    hidden_dropout_prob=0.0,
    hidden_act="gelu",
    vocab_size=TINY_VOCAB,
    type_vocab_size=2,
    max_position_embeddings=40,
    model_max_length=32,
    layer_norm_eps=0.0,
    padding_idx=0,
)
torch.manual_seed(42)
tiny = BertEncoder(tiny_cfg)
tiny.eval()
ids_rows = [
    [1, 5, 6, 7, 2],
    [1, 9, 8, 10, 11, 12, 13, 2],
    [1, 3, 2],
    [1, 20, 21, 22, 0, 0],  # pads INSIDE-batch check (trailing pads)
    [1] + [x % TINY_VOCAB for x in zh_docs[0]["piece_ids"][1:-1]] + [2],
]
tiny_out = last_hidden(tiny, ids_rows)
buf = io.BytesIO()
torch.save(tiny.state_dict(), buf)
(FIX / "tiny_bert_state.zip").write_bytes(buf.getvalue())
numpy.save(FIX / "tiny_bert_out.npy", tiny_out)
srsly.write_json(
    FIX / "tiny_bert_meta.json",
    {
        "vocab_size": TINY_VOCAB,
        "hidden": 16,
        "intermediate": 32,
        "heads": 2,
        "layers": 2,
        "max_position_embeddings": 40,
        "padding_idx": 0,
        "type_vocab_size": 2,
        "layer_norm_eps": 0.0,
        "ids": ids_rows,
        "out_file": "tiny_bert_out.npy",
    },
)
print("tiny out:", tiny_out.shape, "state entries:", len(tiny.state_dict()))

meta["pipeline_docs"] = {k: len(v) for k, v in doc_meta.items()}
meta["encoder_cases"] = ["tiny", "padded"]
srsly.write_json(FIX / "bert_wp_meta.json", meta)
print("done")
