import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc
from spacy.lang.en import English
from spacy.util import compile_prefix_regex, compile_infix_regex, compile_suffix_regex

nlp = spacy.blank("en")
tok = nlp.tokenizer
D = English.Defaults

# Rebuild the special-matcher phrase set exactly like add_special_case does.
prefix_re = compile_prefix_regex(D.prefixes)
suffix_re = compile_suffix_regex(D.suffixes)
infix_re = compile_infix_regex(D.infixes)
plain = Tokenizer = None  # noqa

from spacy.tokenizer import Tokenizer

plain_tok = Tokenizer(
    nlp.vocab,
    rules=None,
    prefix_search=prefix_re.search,
    suffix_search=suffix_re.search,
    infix_finditer=infix_re.finditer,
    token_match=None,
    url_match=D.url_match,
)

matcher = PhraseMatcher(nlp.vocab)
for key in sorted(tok.rules.keys()):
    has_affix = (
        prefix_re.search(key) is not None
        or infix_re.finditer(key) is not None and any(True for _ in infix_re.finditer(key))
        or suffix_re.search(key) is not None
    )
    if has_affix or " " in key:
        phrase_doc = plain_tok(key)
        words = [t.text for t in phrase_doc]
        matcher.add(key, [Doc(nlp.vocab, words=words, spaces=[False] * len(words))])


def probe(words, label):
    doc = Doc(nlp.vocab, words=words, spaces=[False] * len(words))
    matches = matcher(doc)
    out = sorted([(nlp.vocab.strings[m_id], s, e) for _, m_id, s, e in [(0, m_id, s, e) for m_id, s, e in matches]], key=lambda x: (x[1], x[2]))
    print(label, words, "->", out)


probe([":", "(", ":", ")", "D;r"], "A :(:)D;r")
probe([":", "(", ":", ")", ")"], "B :(:))")
probe([":", ")", ":", ")", "x"], "C :):)x")
