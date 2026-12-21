import spacy

nlp = spacy.blank("en")
tok = nlp.tokenizer
for text in [":(:)", ":)", ":(", ":(:)", "x:(:)y", ":)x", ":(:):)"]:
    doc = tok(text)
    print(repr(text), "->", [t.text for t in doc], [bool(t.whitespace_) for t in doc])
print("explain ':(:)' :", tok.explain(":(:)"))
print("rules ':)':", tok.rules.get(":)"))
