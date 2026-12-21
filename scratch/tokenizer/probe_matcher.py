import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.tokens import Doc

nlp = spacy.blank("en")
tok = nlp.tokenizer

def probe(words, spaces=None):
    n = len(words)
    if spaces is None:
        spaces = [False] * n
    doc = Doc(nlp.vocab, words=words, spaces=spaces)
    matches = tok._special_matcher(doc)
    out = [(tok.vocab.strings[m_id], s, e) for m_id, s, e in matches]
    print(words, "->", out)

probe([":", "(", ":", ")"])
probe([":", "(", ":", ")", "D", ")"])
probe([":", ")"])
probe([":", "(", ")"])
print("phrase for :):", None)
# what phrases are registered? check via _special_matcher internals
