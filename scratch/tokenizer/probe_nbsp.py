import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.blank("en")
tok = nlp.tokenizer
for text in ["  tight space", "don't", "y'all", "3a.m.", "a  b"]:
    doc = tok(text)
    words = [t.text for t in doc]
    norms = [t.norm_ for t in doc]
    lex_norms = [nlp.vocab.strings[t.lex.norm] for t in doc]
    overrides = [n != ln for n, ln in zip(norms, lex_norms)]
    print(repr(text))
    print("  words:", words)
    print("  norm_:", norms)
    print("  lex norm:", lex_norms)
    print("  override differs from lexeme:", overrides)
