import json

exc = json.load(open('/Users/sienna/Development/spacy-rs/crates/spacy-tokenizer/src/data/en_exceptions.json'))
key = "don" + chr(39) + "t"
print(key, "in exc:", key in exc, exc.get(key))
key_curly = "don" + chr(8217) + "t"
print(key_curly, "in exc:", key_curly in exc)

rows = [json.loads(l) for l in open('/Users/sienna/Development/spacy-rs/crates/spacy-tokenizer/tests/fixtures/tokenizer_cases.jsonl')]
for r in rows:
    if r["text"] in (key + ".", key):
        print(repr(r["text"]), "->", r["words"], r["spaces"])
