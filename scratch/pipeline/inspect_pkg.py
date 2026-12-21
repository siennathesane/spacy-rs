import srsly, json
MODEL = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
pats = srsly.read_msgpack(MODEL + "/attribute_ruler/patterns")
print("len:", len(pats), "| entry keys:", list(pats[0].keys()))
# patterns -> list of pattern alternatives; each alternative is a LIST of token dicts
feats = {}
alt_lens = {}
tokpat_keys = {}
for p in pats:
    assert isinstance(p["patterns"], list)
    for alt in p["patterns"]:
        assert isinstance(alt, list)
        alt_lens[len(alt)] = alt_lens.get(len(alt), 0) + 1
        for tokpat in alt:
            assert isinstance(tokpat, dict)
            for k, v in tokpat.items():
                tokpat_keys[k] = tokpat_keys.get(k, 0) + 1
                if k == "OP":
                    print("OP token:", json.dumps(tokpat))
attrs_keys = {}
indices = [p["index"] for p in pats]
for p in pats:
    for k in p["attrs"].keys():
        attrs_keys[k] = attrs_keys.get(k, 0) + 1
print("token pattern features used:", tokpat_keys)
print("alternative lengths:", alt_lens)
print("attrs keys used:", attrs_keys)
print("indices distinct:", len(set(indices)), "min/max:", min(indices), max(indices), "monotonic:", indices == sorted(indices) and indices == list(range(len(pats))))
print("SAMPLE[0:2]:", json.dumps(pats[:2])[:1200])
