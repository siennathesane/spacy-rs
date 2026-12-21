import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.blank("en")
tok = nlp.tokenizer
for text in [
    ":(:)",
    ":(:)D;r",
    ":(:)D;x",
    ":(:))",
    ":(:))x",
    ":):)x",
    ":x)y",
    ":)x)",
    ":(:)" + "D",
    "x :(:)D;r y",
    ":(:)D;“'‘“’?r)",
    "ب(>}€£óóíßöx :(:)D;“'‘“’?r) x:€£¥%¥§%°£",
]:
    doc = tok(text)
    print(repr(text), "->", [t.text for t in doc])
