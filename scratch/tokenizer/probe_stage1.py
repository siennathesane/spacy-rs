import spacy
from spacy.tokenizer import Tokenizer

nlp = spacy.blank("en")
from spacy.util import compile_prefix_regex, compile_suffix_regex, compile_infix_regex
from spacy.lang.en import English

D = English.Defaults
plain = Tokenizer(
    nlp.vocab,
    rules=None,
    prefix_search=compile_prefix_regex(D.prefixes).search,
    suffix_search=compile_suffix_regex(D.suffixes).search,
    infix_finditer=compile_infix_regex(D.infixes).finditer,
    token_match=None,
    url_match=D.url_match,
)

for text in [
    ":(:)",
    ":(:):)",
    ":(:)D;x",
    ":(:)D;",
    ":):)",
    ":(",
    "x:(:)y",
    "D:D:",
    ":)",
]:
    doc = plain(text)
    print(repr(text), "->", [t.text for t in doc], [bool(t.whitespace_) for t in doc])
