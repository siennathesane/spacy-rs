"""Generate an ADDITIONAL randomized differential corpus:
  - word forms sampled from the dictionaries (words.dawg keys via iter_known_words)
  - morphological variants built from paradigms
  - random Cyrillic/Latin/hyphenated strings (OOV paths)
  - the uk/г and ru/ё substituted forms

Same output schema as gen_fixture.py. Version pins asserted.
"""

import json
import random
import sys
from pathlib import Path

import importlib.metadata as im
import pymorphy3
import spacy
from spacy.lang.ru.lemmatizer import RussianLemmatizer
from spacy.lang.uk.lemmatizer import UkrainianLemmatizer
from spacy.tokens import Doc, MorphAnalysis
from spacy.vocab import Vocab

assert im.version("pymorphy3") == "2.0.6"
assert spacy.__version__ == "3.8.21"

random.seed(20261222)

LEMMA_CASE_COMBOS = [
    ("", {}),
    ("NOUN", {"Case": "Gen", "Number": "Sing"}),
    ("VERB", {}),
    ("ADJ", {"Case": "Ins", "Number": "Plur"}),
    ("PROPN", {"Case": "Dat", "Number": "Sing"}),
    ("NUM", {}),
    ("PUNCT", {}),
]


def lemma_cases(lemmatizer, word):
    vocab = lemmatizer.vocab
    doc = Doc(vocab, words=[word])
    token = doc[0]
    out = []
    for pos, morph in LEMMA_CASE_COMBOS:
        token.pos = vocab.strings.add(pos) if pos else 0
        morph_str = "|".join(f"{k}={v}" for k, v in morph.items())
        token.morph = MorphAnalysis(vocab, morph_str)
        out.append({"pos": pos, "morph": morph, "lemmas": lemmatizer._pymorphy_lemmatize(token)})
    return out


def sample_dict_words(morph, n):
    """Sample word forms from words.dawg via iter_known_words."""
    words = []
    for word, tag, normal_form, para_id, idx in morph.dictionary.iter_known_words():
        words.append(word)
    random.shuffle(words)
    return words[:n]


def random_strings(n, alphabet, min_len, max_len):
    out = set()
    while len(out) < n:
        ln = random.randint(min_len, max_len)
        out.add("".join(random.choice(alphabet) for _ in range(ln)))
    return sorted(out)


def hyphenate(words, n):
    out = set()
    while len(out) < n:
        a, b = random.sample(words, 2)
        style = random.choice(["-", "-", "-", "-то", "-ка", "-таки"])
        w = a + "-" + (b if style == "-" else b + style)
        if len(w) < 25:
            out.add(w)
    return sorted(out)


RU_ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
UK_ALPHABET = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"


def dump(lang, words, out_path):
    morph = pymorphy3.MorphAnalyzer(lang=lang)
    if lang == "ru":
        lemmatizer = RussianLemmatizer(Vocab(), None, mode="pymorphy3")
    else:
        lemmatizer = UkrainianLemmatizer(Vocab(), None, mode="pymorphy3")
    entries = []
    for w in words:
        parses = morph.parse(w)
        entries.append({
            "word": w,
            "parses": [
                {"word": p.word, "tag": str(p.tag), "normal_form": p.normal_form, "score": p.score}
                for p in parses
            ],
            "lemma_cases": lemma_cases(lemmatizer, w),
        })
    Path(out_path).write_text(
        json.dumps({"lang": lang, "words": entries}, ensure_ascii=False, indent=1),
        encoding="utf8",
    )
    print(f"{lang}: {len(entries)} words -> {out_path}")


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    ru = pymorphy3.MorphAnalyzer(lang="ru")
    uk = pymorphy3.MorphAnalyzer(lang="uk")

    ru_dict_words = sample_dict_words(ru, 1500)
    uk_dict_words = sample_dict_words(uk, 800)

    # morphological variants: inflect sampled lexemes through their paradigms
    ru_forms = set()
    for word, tag, nf, para_id, idx in ru.dictionary.iter_known_words():
        if random.random() < 0.02:
            para = ru.dictionary.build_paradigm_info(para_id)
            stem = ru.dictionary.build_stem(ru.dictionary.paradigms[para_id], idx, word)
            for prefix, _tag, suffix in random.sample(para, min(3, len(para))):
                ru_forms.add(prefix + stem + suffix)
    ru_forms = sorted(ru_forms)[:1200]

    uk_forms = set()
    for word, tag, nf, para_id, idx in uk.dictionary.iter_known_words():
        if random.random() < 0.03:
            para = uk.dictionary.build_paradigm_info(para_id)
            stem = uk.dictionary.build_stem(uk.dictionary.paradigms[para_id], idx, word)
            for prefix, _tag, suffix in random.sample(para, min(3, len(para))):
                uk_forms.add(prefix + stem + suffix)
    uk_forms = sorted(uk_forms)[:800]

    ru_random = random_strings(500, RU_ALPHABET, 4, 14)
    uk_random = random_strings(350, UK_ALPHABET, 4, 14)
    ru_hyph = hyphenate(ru_dict_words[:600], 200)
    uk_hyph = hyphenate(uk_dict_words[:400], 120)
    mixed = random_strings(120, RU_ALPHABET.upper() + RU_ALPHABET + "latin-0123456789", 3, 12)

    dump("ru", sorted(set(ru_dict_words + ru_forms + ru_random + ru_hyph + mixed)),
         out_dir / "random_ru_words.json")
    dump("uk", sorted(set(uk_dict_words + uk_forms + uk_random + uk_hyph)),
         out_dir / "random_uk_words.json")


if __name__ == "__main__":
    main()
