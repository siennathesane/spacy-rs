import json

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.load("en_core_web_sm")
ar = nlp.get_pipe("attribute_ruler")
pats = ar.patterns
kinds = {}
for e in pats:
    for p in e["patterns"]:
        t = p[0].get("TAG") if p else None
        kinds[type(t).__name__] = kinds.get(type(t).__name__, 0) + 1
print("TAG value types:", kinds)

bare = {}
for e in pats:
    for p in e["patterns"]:
        if len(p) == 1 and "TAG" in p[0]:
            tag = p[0]["TAG"]
            if isinstance(tag, str):
                bare.setdefault(tag, []).append(e["attrs"])
dups = {t: v for t, v in bare.items() if len(v) > 1}
print("string tags with multiple bare rules:", len(dups))
for t, v in list(dups.items())[:8]:
    print(t, v)
print("total bare string tags:", len(bare))

cc = [e for e in pats if '"CC"' in json.dumps(e["patterns"])]
print(json.dumps(cc[:8], indent=0)[:2000])
