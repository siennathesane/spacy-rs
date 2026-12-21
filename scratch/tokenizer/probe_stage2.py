import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.symbols import ORTH

nlp = spacy.blank("en")
nlp.tokenizer.add_special_case("New York", [{ORTH: "New"}, {ORTH: " "}, {ORTH: "York"}])
for text in ["New York", "go to New York now", "NewYork", "New  York", "aNew Yorkb"]:
    doc = nlp.tokenizer(text)
    print(repr(text), "->", [t.text for t in doc], [bool(t.whitespace_) for t in doc], repr(doc.text))
