import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.blank("en")
tok = nlp.tokenizer
print("rules contain ':(' :", ":(" in tok.rules)
print("find_suffix('D:('):", tok.find_suffix("D:("))
print("find_prefix('D:('):", tok.find_prefix("D:("))
print("tokenize 'D:(' :", [t.text for t in tok("D:(")])
print("tokenize 'x:(' :", [t.text for t in tok("x:(")])
print("explain 'D:(' :", tok.explain("D:("))
print("tokenize 'D:' :", [t.text for t in tok("D:")])
print("tokenize 'D:D:' :", [t.text for t in tok("D:D:")])
