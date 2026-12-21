import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.blank("en")
tok = nlp.tokenizer
for text in [":(:)", ":)", ":(", ":(:)", "x:(:)y", ":)x", ":(:):)"]:
    doc = tok(text)
    print(repr(text), "->", [t.text for t in doc], [bool(t.whitespace_) for t in doc])
print("explain ':(:)' :", tok.explain(":(:)"))
print("rules ':)':", tok.rules.get(":)"))
