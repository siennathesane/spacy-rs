"""Dissect the da_core_news_trf / sl_core_news_trf transformer blobs:
node chain, trainer_spec, normalizer_spec, piece list shape."""
import sys, struct
assert sys.version_info[:2] == (3, 12), sys.version_info
import importlib.metadata as md
assert md.version("spacy-curated-transformers") == "0.3.1"
assert md.version("curated-tokenizers") == "0.0.10"
assert md.version("spacy") == "3.8.21"
import srsly
from pathlib import Path

SP = Path("/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages")

for wheel in ["da_core_news_trf", "sl_core_news_trf"]:
    pkg = SP / wheel / (wheel + "-3.8.0")
    blob = srsly.msgpack_loads((pkg / "transformer/model").read_bytes())
    print("=" * 30, wheel)
    for i, (node, attrs) in enumerate(zip(blob["nodes"], blob["attrs"])):
        name = node.get("name")
        keys = sorted(attrs.keys())
        print(f"  node {i}: {name}  attrs={keys}")
    # find sentencepiece_encoder node
    for i, (node, attrs) in enumerate(zip(blob["nodes"], blob["attrs"])):
        if node.get("name") == "sentencepiece_encoder":
            raw = attrs["sentencepiece_processor"]
            Path(f"/tmp/{wheel}_sp.proto").write_bytes(raw)
            print(f"  spp proto bytes: {len(raw)} -> /tmp/{wheel}_sp.proto")
            break
