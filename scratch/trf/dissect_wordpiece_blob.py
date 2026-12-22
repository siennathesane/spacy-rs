"""M-WP: dissect the wordpiece (BERT) trf wheel blobs.

Run with: .venv-trf/bin/python -I scratch/trf/dissect_wordpiece_blob.py
(ground truth lives in the track-private venv .venv-trf; recreate with:
  uv venv .venv-trf --python .venv/bin/python
  uv pip install --python .venv-trf/bin/python torch==2.9.1 "spacy-curated-transformers==0.3.1" "curated-transformers==0.1.1" "curated-tokenizers==0.0.10" srsly thinc
  uv pip install --python .venv-trf/bin/python ./vendor/spaCy
  uv pip install --python .venv-trf/bin/python "https://github.com/explosion/spacy-models/releases/download/zh_core_web_trf-3.8.0/zh_core_web_trf-3.8.0-py3-none-any.whl"
  uv pip install --python .venv-trf/bin/python "https://github.com/explosion/spacy-models/releases/download/de_dep_news_trf-3.8.0/de_dep_news_trf-3.8.0-py3-none-any.whl"
Prints, for zh_core_web_trf-3.8.0 and de_dep_news_trf-3.8.0:
  - node graph (names + refs)
  - wordpiece_encoder node attrs (payload types + sizes, vocab format)
  - adapter chain, with_strided_spans attrs, root nO
  - PyTorchWrapper shim keys/state-dict name inventory (first few)
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import importlib.metadata as md

import srsly

assert md.version("spacy-curated-transformers") == "0.3.1", md.version(
    "spacy-curated-transformers"
)
assert md.version("curated-transformers") == "0.1.1", md.version("curated-transformers")
assert md.version("curated-tokenizers") == "0.0.10", md.version("curated-tokenizers")

import spacy

assert spacy.__version__ == "3.8.21", f"version pin: {spacy.__version__}"

VENV = "/Users/sienna/Development/spacy-rs/.venv-trf/lib/python3.12/site-packages"
MODELS = [
    ("zh", f"{VENV}/zh_core_web_trf/zh_core_web_trf-3.8.0"),
    ("de", f"{VENV}/de_dep_news_trf/de_dep_news_trf-3.8.0"),
]

for tag, model_dir in MODELS:
    blob = open(f"{model_dir}/transformer/model", "rb").read()
    print(f"\n===== {tag} blob size: {len(blob)/1e6:.1f} MB")
    msg = srsly.msgpack_loads(blob)
    nodes, attrs, params, shims = (msg[k] for k in ("nodes", "attrs", "params", "shims"))
    print("params:", params)
    for i, (node, attr, shim) in enumerate(zip(nodes, attrs, shims)):
        name = node["name"]
        refs = node.get("refs")
        dims = node.get("dims")
        print(f"node {i}: {name} refs={refs} dims={dims}")
        for k, v in attr.items():
            if isinstance(v, bytes):
                head = v[:64]
                try:
                    dec = srsly.msgpack_loads(v)
                    print(f"    attr {k!r}: bytes({len(v)}) -> msgpack {type(dec).__name__}")
                    if isinstance(dec, bytes):
                        dec2 = srsly.msgpack_loads(dec)
                        print(f"      inner: {type(dec2).__name__} = {str(dec2)[:120]}")
                    elif isinstance(dec, dict):
                        for dk, dv in dec.items():
                            print(f"      {dk!r}: {type(dv).__name__} {str(dv)[:100]}")
                    elif isinstance(dec, list):
                        print(f"      list len={len(dec)} head={dec[:5]}")
                    else:
                        print(f"      value = {str(dec)[:200]}")
                except Exception:
                    print(f"    attr {k!r}: bytes({len(v)}) head={head!r}")
            elif isinstance(v, (list, tuple)):
                print(f"    attr {k!r}: {type(v).__name__} len={len(v)} head={v[:4]}")
            else:
                print(f"    attr {k!r}: {type(v).__name__} = {str(v)[:200]}")
        if shim:
            print(f"    shims: {len(shim)} entries")
            for j, s in enumerate(shim):
                if isinstance(s, bytes):
                    d = srsly.msgpack_loads(s)
                    print(f"      shim[{j}]: msgpack keys={list(d.keys())}")
                    if "config" in d:
                        print(f"        config: {str(d['config'])[:400]}")
                    if "state" in d:
                        import io
                        import zipfile

                        st = d["state"]
                        if isinstance(st, bytes):
                            zf = zipfile.ZipFile(io.BytesIO(st))
                            names = [
                                n
                                for n in zf.namelist()
                                if n.endswith(("data.pkl",))
                            ]
                            print(
                                f"        state: torch.save zip, entries={len(zf.namelist())}, pkl={names}"
                            )
                        else:
                            print(f"        state: {type(st).__name__} keys={list(st.keys())[:8]}")
                else:
                    print(f"      shim[{j}]: {type(s).__name__} = {str(s)[:100]}")

    # wordpiece vocab payload: exact serialization
    for i, (node, attr) in enumerate(zip(nodes, attrs)):
        if node["name"] == "wordpiece_encoder":
            vp = attr["wordpiece_processor"]
            print(f"\nwordpiece_processor attr: bytes({len(vp)})")
            lines = vp.decode("utf8").split("\n")
            print(f"utf8 text: {len(lines)} lines (newline-joined vocab list)")
            print(f"  first 12: {lines[:12]}")
            print(f"  last 5: {lines[-5:]}")
            cjk = [ln for ln in lines if any("\u4e00" <= c <= "\u9fff" for c in ln)]
            print(f"  CJK pieces: {len(cjk)}, e.g. {cjk[:8]}")
            print(f"  ##-continuations: {sum(1 for ln in lines if ln.startswith('##'))}")
            print(f"  empty lines: {sum(1 for ln in lines if ln == '')}")
            for sp in ("[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"):
                if sp in lines:
                    print(f"  special {sp} -> id {lines.index(sp)}")
            # multi-char CJK pieces (would need more than per-char handling)?
            multi_cjk = [
                ln
                for ln in lines
                if sum(1 for c in ln if "\u4e00" <= c <= "\u9fff") > 1
            ]
            print(f"  multi-CJK-char pieces: {len(multi_cjk)} e.g. {multi_cjk[:5]}")
            # pieces mixing CJK and non-CJK
            mixed = [
                ln
                for ln in lines
                if any("\u4e00" <= c <= "\u9fff" for c in ln)
                and any(not ("\u4e00" <= c <= "\u9fff") for c in ln.replace("##", ""))
            ]
            print(f"  mixed CJK/non-CJK pieces: {len(mixed)} e.g. {mixed[:5]}")
