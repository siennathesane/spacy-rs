import spacy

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
