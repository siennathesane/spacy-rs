# Generates all differential-test fixtures for spacy-strings and spacy-core
# against the installed spaCy v3.8.21 + en_core_web_sm 3.8.0.
#
# Run: /Users/sienna/Development/spacy-rs/.venv/bin/python -I gen_fixtures.py

import json
import random

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.strings import StringStore, get_string_id
from spacy.tokens import Doc, Span

OUT_STRINGS = "/Users/sienna/Development/spacy-rs/crates/spacy-strings/tests/fixtures"
OUT_CORE = "/Users/sienna/Development/spacy-rs/crates/spacy-core/tests/fixtures"
MODEL = "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"


def w(path, obj):
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", path)


def str_hashes():
    """150+ strings covering empty/single chars/ASCII/unicode/long + fuzz."""
    strings = [
        "", "a", "A", "z", "0", "1", "9", "!", ".", "?", "$", "€", "£", "¥", "-", "_",
        "hello", "Hello", "HELLO", "world", "Apple", "apple", "APPLE", "the", "The",
        "NOUN", "VERB", "IS_ALPHA", "ORTH", "MORPH", "_", "acl", "nsubj", "ROOT",
        "Number=Sing|Person=3", "Number=Plur", "Person=3|Number=Sing", "POS=PROPN",
        "café", "Café", "CAFÉ", "über", "Über", "naïve", "résumé", "∃x∀y", "ß", "ẞ",
        "İ", "ı", "ǅ", "Ǆ", "ǆ", "Σ", "ς", "σ", "ὠ", "ᾈ",
        "北京", "北京 ohio", "東京", "日本語のテキスト", "한국어", "العربية", "עברית", "русский",
        "Russian", "ελληνικά", "ไทย", "Čeština", "Čau", "日本",
        "🙂", "🙂🙃", "👨‍👩‍👧‍👦", "🇺🇸", "❤️", "é️",
        "10.9", "1,000", "1/2", "1st", "22nd", "3rd", "4th", "-5", "+42", "~7", "±1",
        "zero", "twenty", "hundredth", "gajillion",
        "user@example.com", "user@example.com.", "a@b.c", "@x.y", "x@",
        "http://example.com", "https://a.b/c?d=e", "www.example.com", "www.",
        "example.com", "example.com/", "example.co.uk:8080/x", "sub.domain.io.",
        "10.0.0.1", "192.168.1.1", "999.999.999.999", "foo.bar.baz",
        "a.b", "a.b.", ".a.b", "a..b", "...", "....", "a b", " ", "  ", "\t", "\n",
        "supercalifragilisticexpialidocious", "a" * 100, "a" * 99, "b" * 300,
        "x" * 7, "x" * 8, "x" * 9, "ab" * 4, "abc" * 5,
        "\u00a0", "\u2003", "\u200b", "\u001c", "\u0085", "\u3000", "",
        "½", "²", "Ⅷ", "①", "⑳", "㊙", "Ⅻ", "ⅰ", "Ａ", "ａ",
        "don't", "don't's", "’s", "“quote”", "«guillemet»", "“", "”", "„", "’",
        "—", "–", "--", "---", "——", "…", "，", "。", "！",
        "re-hashed", "U.S.A.", "U.S.", "can't've", "y'all",
    ]
    # deterministic fuzz: random unicode strings
    rng = random.Random(42)
    pools = [
        lambda: chr(rng.randint(0x20, 0x7E)),
        lambda: chr(rng.randint(0xA0, 0x2FF)),
        lambda: chr(rng.randint(0x370, 0x5FF)),
        lambda: chr(rng.randint(0x4E00, 0x9FFF)),
        lambda: chr(rng.randint(0x1F300, 0x1F6FF)),
        lambda: chr(rng.randint(0x0, 0x10FFFF)),
    ]
    for _ in range(120):
        n = rng.randint(1, 40)
        pool = rng.choice(pools)
        strings.append("".join(pool() for _ in range(n)))
    # long mixed string
    strings.append(("The quick brown fox. " * 30)[:517])

    hashes = {s: (get_string_id(s) if s else None) for s in strings}
    raw_hashes = {}
    from spacy.strings import hash_string as hs
    for s in strings:
        raw_hashes[s] = hs(s)

    data = {
        "hashes": [  # hash_string (raw murmur64a, seed 1) for every string
            {"string": s, "hash": raw_hashes[s]} for s in strings
        ],
        "get_string_id": {  # symbol-aware ids ("", symbols, else murmur)
            s: (get_string_id(s) if s else 0) for s in strings
        },
    }
    w(f"{OUT_STRINGS}/string_hashes.json", data)

    # store operation fixture: replayed against a real Python StringStore so
    # every expectation (including len) is observed, not hand-computed.
    script = [
        ("add", "NOUN"), ("add", "IS_ALPHA"), ("add", ""), ("add", "apple"),
        ("add", "apple"), ("add", "_"), ("add", "北京"),
        ("len", None),
        ("get", 0), ("get", 92), ("get", 456), ("get", raw_hashes["apple"]),
        ("get", 999999),
        ("contains", "NOUN"), ("contains", "mango"), ("contains", ""),
        ("find", "apple"), ("find", "mango"), ("find", "NOUN"),
    ]
    store = StringStore()
    ops = []
    for op, arg in script:
        if op == "add":
            ops.append({"op": "add", "arg": arg, "expect": store.add(arg)})
        elif op == "len":
            ops.append({"op": "len", "expect": len(store)})
        elif op == "get":
            try:
                r = store[arg]
            except KeyError:
                r = None
            ops.append({"op": "get", "arg": arg, "expect": r})
        elif op == "contains":
            ops.append({"op": "contains", "arg": arg, "expect": arg in store})
        elif op == "find":
            try:
                r = store[arg]
            except KeyError:
                r = None
            ops.append({"op": "find", "arg": arg, "expect": r})
    # remaining ops observed after replaying the sequence
    ops.append({"op": "iter", "expect": list(store)})
    ops.append({"op": "to_json_sorted", "expect": json.loads(store.to_bytes())})
    w(f"{OUT_STRINGS}/store_ops.json", ops)


def model_strings():
    """Full-model strings.json round trip: count + sample lookups; plus a
    committed subset (<1MB) with the same sorted-array format."""
    with open(f"{MODEL}/vocab/strings.json", "rb") as f:
        raw = f.read()
    strings = json.loads(raw)
    store = StringStore(strings)
    sample_keys = [s for s in strings[:20]] + [
        "apple", "the", "Hello", "北京", "🙂", "don't", "NOUN", "hello"
    ]
    samples = []
    for s in sample_keys:
        if s in store:
            h = store[s]
            samples.append({"string": s, "hash": h, "roundtrip": store[h] == s})
    data = {
        "n_file": len(strings),
        "n_store": len(store),
        "is_sorted": strings == sorted(strings),
        "samples": samples,
    }
    w(f"{OUT_STRINGS}/model_strings_meta.json", data)
    # committed subset: every 7th string plus the samples, re-sorted; reserved
    # symbol names are excluded (StringStore never interns them, so they
    # would break the n_file == n_store byte-identity round trip)
    from spacy.symbols import IDS as SYMBOL_IDS
    subset = sorted(set(strings[::7] + [s for s in sample_keys if s not in SYMBOL_IDS]))
    w(f"{OUT_STRINGS}/strings_subset.json", subset)
    subset_store = StringStore(subset)
    subset_meta = {
        "n_file": len(subset),
        "n_store": len(subset_store),
        "is_sorted": subset == sorted(subset),
        "samples": [
            {"string": s, "hash": subset_store[s], "roundtrip": subset_store[subset_store[s]] == s}
            for s in sample_keys if s in subset_store
        ],
    }
    w(f"{OUT_STRINGS}/strings_subset_meta.json", subset_meta)


def vocab_state():
    """Model Vocab ground data: lexeme_norm table + stop words + lang."""
    nlp = spacy.load("en_core_web_sm")
    vocab = nlp.vocab
    lt = vocab.lookups.get_table("lexeme_norm")
    w(f"{OUT_CORE}/lexeme_norm.json", {str(k): v for k, v in lt.items()})
    w(f"{OUT_CORE}/stop_words.json", sorted(nlp.Defaults.stop_words))
    w(f"{OUT_CORE}/vocab_meta.json", {"lang": vocab.lang, "n_strings": len(vocab.strings)})


def str_predicates():
    """String-level Python predicate parity fixture (case predicates etc.)."""
    cases = [
        "", "a", "A", "1", "a1", "1a", "ab", "AB", "aB", "Ab", "ABC", "abc",
        "ǅ", "Ǆ", "ǆ", "ǅa", "Ǆa", "aǄ", "Ǆǅ", "ǅǄ", "ǆǅ",
        "İ", "ı", "i", "I", "iI", "Ii", "ß", "SS", "ss", "ΣΣ", "σς", "ςσ",
        "Hello", "hello world", "Hello World", "helloWorld", "HelloWorld",
        "123", "12a", "a12", " ", "  ", "\t", "a b", "A b", " a", "a ",
        "ᾈ", "ᾈ𝈀", "Ⅷ", "ⅰⅱ", "Ⅰ", "ⅡⅢ", "ａ", "Ａ", "ａＡ",
        "café", "CAFÉ", "Café", "ééé", "ÉÉÉ", "Ééé",
        "🙂", "🙂a", "a🙂", "🙂A", "A🙂",
        "-", "—", "$", "€$", "don't", "DON'T", "Don't",
    ]
    out = []
    for s in cases:
        out.append({
            "string": s,
            "islower": s.islower(),
            "isupper": s.isupper(),
            "istitle": s.istitle(),
            "isalpha": s.isalpha(),
            "isdigit": s.isdigit(),
            "isspace": s.isspace(),
        })
    # char-level predicates on tricky + random codepoints
    cps = [
        0x41, 0x61, 0x30, 0xB2, 0xB3, 0xB9, 0x2070, 0x2079, 0xBD, 0xBC, 0xBE,
        0x2160, 0x2170, 0x2460, 0x24B6, 0xFF21, 0xFF41, 0x1C4, 0x1C5, 0x1C6,
        0x130, 0x131, 0xDF, 0x1E9E, 0x3A3, 0x3C2, 0x3C3, 0x1F88, 0xFB00,
        0x1C, 0x1D, 0x1E, 0x1F, 0x85, 0xA0, 0x2000, 0x200B, 0x3000, 0x20,
        0x2028, 0x2029, 0x1680, 0xD800, 0x10FFFF, 0x2E80, 0x4E00, 0x1F600,
        0x24B0, 0x110000 - 1, 0x7F, 0x2C60, 0xA7B0, 0x3400, 0x24EA,
        0x10100, 0x1E900, 0x11300, 0x1D400, 0x3007, 0x3072, 0x30FC, 0x953,
    ]
    import unicodedata
    rng = random.Random(7)
    cps += [rng.randrange(0x110000) for _ in range(120)]
    chars = []
    for cp in sorted(set(cps)):
        if 0xD800 <= cp <= 0xDFFF:  # lone surrogates: skip (not valid Rust chars)
            continue
        c = chr(cp)
        chars.append({
            "cp": cp,
            "isalpha": c.isalpha(),
            "isdigit": c.isdigit(),
            "isspace": c.isspace(),
            "islower": c.islower(),
            "isupper": c.isupper(),
            "ispunct": unicodedata.category(c).startswith("P"),
            "iscurrency": unicodedata.category(c) == "Sc",
        })
    w(f"{OUT_CORE}/str_preds.json", {"strings": out, "chars": chars})


def lexemes():
    """200+ words incl. tricky unicode: full lexeme derivation parity."""
    nlp = spacy.load("en_core_web_sm")
    vocab = nlp.vocab
    # sample from model vocab
    all_strings = list(vocab.strings)
    rng = random.Random(1234)
    sample = rng.sample([s for s in all_strings if s and len(s) < 30 and s.isprintable()], 140)
    words = [
        "hello", "Hello", "HELLO", "the", "The", "THE", "apple", "Apple",
        "1,000", "10.5", "1/2", "1st", "22nd", "3rd", "4th", "-5", "+42", "~7", "±1",
        "twenty", "first", "hundredth", "gajillion", "bazillionth",
        "http://example.com", "https://a.b/c", "www.example.com", "example.com",
        "example.com/", "sub.domain.io.", "foo.bar.baz", "10.0.0.1", "192.168.1.1",
        "user@example.com", "a@b.c", "not-email", "@x.y", "x@y.z",
        "NOUN", "IS_ALPHA", "_", "MORPH", "nsubj",
        "café", "Über", "naïve", "ß", "ẞ", "İ", "ı", "ǅ", "Ǆ", "ǆ", "Σ", "ς",
        "北京", "東京", "🙂", "🙂🙃", "👨‍👩‍👧‍👦", "½", "²", "Ⅷ", "①", "Ａ", "ａ",
        "“", "”", "«", "»", "‘", "’", "„", "‟", "‹", "❮", "❯", "``", "''", "`",
        "(", ")", "[", "]", "{", "}", "<", ">",
        " ", "  ", "\t", "\n", "\u00a0", "\u2003", "\u200b", "\u001c",
        "$", "€", "£", "¥", "₹", "₩", "₺", "₣",
        "-", "—", "–", "--", "…", "，", "。", "！", "？",
        "don't", "’s", "'s", "U.S.A.", "re-hash", "supercalifragilisticexpialidocious",
        "a" * 100, "b" * 99, "Ab" * 50, "K9", "x2", "COVID-19", "e.g.", "U.S.",
        "can't've", "y'all", "3D", "9mm", "WiFi", "iOS", "iPhone", "XMLHttpRequest",
    ] + sample
    seen = set()
    uniq = []
    for wd in words:
        if wd not in seen:
            seen.add(wd)
            uniq.append(wd)

    out = []
    for wd in uniq:
        lex = vocab[wd]
        flags = {
            "is_alpha": lex.is_alpha, "is_ascii": lex.is_ascii,
            "is_digit": lex.is_digit, "is_lower": lex.is_lower,
            "is_punct": lex.is_punct, "is_space": lex.is_space,
            "is_title": lex.is_title, "is_upper": lex.is_upper,
            "like_url": lex.like_url, "like_num": lex.like_num,
            "like_email": lex.like_email, "is_stop": lex.is_stop,
            "is_bracket": lex.is_bracket, "is_quote": lex.is_quote,
            "is_left_punct": lex.is_left_punct, "is_right_punct": lex.is_right_punct,
            "is_currency": lex.is_currency,
        }
        out.append({
            "string": wd,
            "orth": lex.orth,
            "lower": lex.lower,
            "norm": lex.norm,
            "shape": lex.shape,
            "prefix": lex.prefix,
            "suffix": lex.suffix,
            "lang": lex.lang,
            "length": len(wd),
            "cluster": lex.cluster,
            "rank": lex.rank,
            "flags": flags,
            # expected *_ strings for convenience
            "lower_": lex.lower_, "norm_": lex.norm_, "shape_": lex.shape_,
            "prefix_": lex.prefix_, "suffix_": lex.suffix_, "lang_": lex.lang_,
        })
    w(f"{OUT_CORE}/lexemes.json", out)


def morph_cases():
    """Morphology canonicalization + hashes."""
    nlp = spacy.load("en_core_web_sm")
    vocab = nlp.vocab
    strings = [
        "", "_", "Number=Sing", "Person=3|Number=Sing", "Number=Sing|Person=3",
        "Number=Sing,Plur", "Number=Plur,Sing", "Mood=Ind|Number=Sing,Plur|Person=3",
        "VerbForm=Fin|Tense=Pres", "Tense=Pres|VerbForm=Fin",
        "Case=Nom|Gender=Masc|Number=Sing", "Aspect=Perf|Aspect=Prosp",
        "Polarity=Pos|Polarity=Neg", "POS=NOUN|Number=Sing", "POS=noun|Number=Sing",
        "POS=Propn|Number=Sing", "POS=X", "POS=Q", "Number=X,Y,Z",
        "Abc=Def", "x=y", "A=B|A=C|B=D", "Foreign=Yes|Typo=Yes",
        "Degree=Cmp", "NumType=Card", "Art=Def",
    ]
    morph = vocab.morphology
    seen = {}
    out = []
    for s in strings:
        key = morph.add(s)
        seen[s] = key
        out.append({"input": s, "key": key, "canonical": morph.get(key)})
    # equal keys for order-insensitive inputs
    groups = [
        ["Person=3|Number=Sing", "Number=Sing|Person=3"],
        ["Number=Sing,Plur", "Number=Plur,Sing"],
        ["Tense=Pres|VerbForm=Fin", "VerbForm=Fin|Tense=Pres"],
    ]
    w(f"{OUT_CORE}/morph_cases.json", {"cases": out, "equal_groups": groups})


def tag_map():
    """tag_map.json equivalent, derived from the model's attribute ruler
    (en_core_web_sm 3.8.0 ships patterns, not tag_map.json — the patterns
    with a bare {"TAG": x} pattern encode exactly the tag→POS/Morph map)."""
    nlp = spacy.load("en_core_web_sm")
    ar = nlp.get_pipe("attribute_ruler")
    from spacy.symbols import NAMES as SYM_NAMES
    tag_map = {}
    for entry in ar.patterns:
        for pattern in entry["patterns"]:
            attrs = entry["attrs"]
            # only exact [{"TAG": x}] patterns encode the pure tag map
            if len(pattern) == 1 and set(pattern[0].keys()) == {"TAG"}:
                tag = pattern[0]["TAG"]
                pos = attrs.get("POS")
                morph_str = attrs.get("MORPH", "")
                if pos is None:
                    continue
                pos_name = pos if isinstance(pos, str) else SYM_NAMES[pos]
                if morph_str == "_":
                    morph_str = ""
                existing = tag_map.get(tag)
                if existing is None:
                    tag_map[tag] = {"POS": pos_name, "Morph": morph_str}
                else:
                    assert existing == {"POS": pos_name, "Morph": morph_str}, (tag, existing, pos_name, morph_str)
    w(f"{OUT_CORE}/tag_map.json", tag_map)
    print("tag map size:", len(tag_map))


def docs():
    """Doc construction cases: words/spaces, annotations, ents, heads/sents."""
    nlp = spacy.load("en_core_web_sm")
    vocab = nlp.vocab

    def tok_lines(doc):
        return [
            {
                "i": t.i,
                "idx": t.idx,
                "text": t.text,
                "text_with_ws": t.text_with_ws,
                "whitespace_": t.whitespace_,
                "is_sent_start": t.is_sent_start,
                "is_sent_end": t.is_sent_end,
                "ent_iob": t.ent_iob,
                "ent_iob_": t.ent_iob_,
                "ent_type_": t.ent_type_,
                "head": t.head.i,
                "is_title": t.is_title,
                "like_num": t.like_num,
                "is_punct": t.is_punct,
                "is_stop": t.is_stop,
                "lower_": t.lower_,
                "norm_": t.norm_,
                "shape_": t.shape_,
            }
            for t in doc
        ]

    cases = []

    def add_case(name, words, spaces, **kwargs):
        ents = kwargs.pop("ents", None)
        doc = Doc(vocab, words=words, spaces=spaces, **kwargs)
        if ents:
            doc.set_ents([Span(doc, s, e, label=l) for s, e, l in ents])
        case = {
            "name": name,
            "words": words,
            "spaces": spaces,
            "ents": ents or [],
            "tags": kwargs.get("tags"),
            "pos": kwargs.get("pos"),
            "lemmas": kwargs.get("lemmas"),
            "morphs": kwargs.get("morphs"),
            "heads": kwargs.get("heads"),
            "deps": kwargs.get("deps"),
            "text": doc.text,
            "tokens": tok_lines(doc),
            "ents_out": [[e.start, e.end, e.label_] for e in doc.ents],
            "sents": [[s.start, s.end] for s in doc.sents] if doc.has_annotation("SENT_START") else None,
            "spans": [[s.start, s.end, s.text, s.start_char, s.end_char]
                      for s in [doc[0:2], doc[1:4] if len(doc) > 3 else doc[0:len(doc)],
                                doc[len(doc)-1:len(doc)] if len(doc) else doc[0:0]]],
        }
        cases.append(case)

    add_case("basic", ["Hello", "world", "!"], [True, True, False])
    add_case("empty", [], [])
    add_case("single", ["hi"], [False])
    add_case("single_trailing", ["hi"], [True])
    add_case("trailing_space", ["hello", "world"], [True, True])
    add_case("no_trailing", ["hello", "world"], [True, False])
    add_case("double_space_word", ["a", " ", "b"], [True, False, False])
    add_case("space_token_mid", ["x", " ", "y"], [True, False, True])
    add_case("leading_space_token", [" ", "a"], [False, True])
    add_case("tab_token", ["\t", "a"], [False, True])
    add_case("newlines", ["a", "\n", "\n", "b"], [False, True, True, False])
    add_case("unicode", ["北京", "是", "大", "城市"], [True, True, False, False])
    add_case("emoji", ["I", "like", "🙂", "!"], [True, True, False, False])
    add_case("empty_string_word_free", ["a", "b"], [False, False])

    # annotated: tags/pos/lemmas/morphs
    add_case(
        "annotated_basic",
        ["Dogs", "run", "fast"],
        [True, True, False],
        tags=["NNS", "VBZ", "RB"],
        pos=["NOUN", "VERB", "ADV"],
        lemmas=["dog", "run", "fast"],
        morphs=["Number=Plur", "Number=Sing|Person=3|Tense=Pres|VerbForm=Fin", "Degree=Pos"],
    )
    add_case(
        "annotated_morph_empty",
        ["Dogs", "run"],
        [True, False],
        morphs=["Number=Plur", ""],
    )
    # ents (NER input shape: (start, end, label))
    add_case(
        "ents_basic",
        ["Apple", "is", "hiring", "in", "London", "."],
        [True, True, True, True, False, False],
        ents=[(0, 1, "ORG"), (4, 5, "GPE")],
    )
    add_case(
        "ents_adjacent",
        ["John", "Smith", "visited", "Berlin"],
        [True, False, True, False],
        ents=[(0, 2, "PERSON"), (3, 4, "GPE")],
    )
    add_case(
        "ents_full_coverage",
        ["New", "York", "City"],
        [True, True, False],
        ents=[(0, 3, "GPE")],
    )

    # heads/deps: parsed docs (sent starts recomputed from parse)
    add_case(
        "parse_one_sent",
        ["She", "runs", "fast"],
        [True, True, False],
        heads=[1, 1, 1],
        deps=["nsubj", "ROOT", "advmod"],
    )
    add_case(
        "parse_two_sents_words",
        ["One", ".", "Two", "."],
        [True, False, True, False],
        heads=[1, 1, 3, 3],
        deps=["nummod", "ROOT", "nummod", "ROOT"],
    )
    add_case(
        "parse_left_branching",
        ["a", "b", "c", "d"],
        [True, True, True, False],
        heads=[1, 2, 3, 3],
        deps=["dep", "dep", "dep", "ROOT"],
    )
    add_case(
        "parse_right_branching",
        ["a", "b", "c", "d"],
        [True, True, True, False],
        heads=[3, 3, 3, 3],
        deps=["dep", "dep", "dep", "ROOT"],
    )
    add_case(
        "parse_nonprojective",
        ["a", "b", "c", "d", "e"],
        [True] * 4 + [False],
        heads=[1, 3, 3, 4, 4],
        deps=["dep", "dep", "dep", "ROOT", "dep"],
    )
    add_case(
        "heads_no_deps_set",
        ["a", "b", "c"],
        [True, True, False],
        heads=[1, 1, 1],
        deps=["", "", ""],
    )

    # real tokenizer outputs, rebuilt through the Doc(vocab, words, spaces)
    # constructor (the Doc-construction seam this port covers; the tokenizer's
    # own special-case token-struct overwrites are tokenizer.pyx territory and
    # only affect sent_start/ent state of the overwritten token, not Doc
    # construction semantics)
    for text in [
        "Hello world! My name is Sienna.",
        "It’s 10.5°C outside…",
        "NOUN VERB apple",
        "  leading spaces",
        "trailing spaces  ",
        "multiple    spaces here",
        "Mr. Smith Jr. went to Washington, D.C.",
    ]:
        tok = nlp.tokenizer(text)
        words = [t.text for t in tok]
        spaces = [bool(t.whitespace_) for t in tok]
        doc = Doc(vocab, words=words, spaces=spaces)
        case = {
            "name": f"tokenized:{text!r}",
            "words": words,
            "spaces": spaces,
            "ents": [],
            "text": doc.text,
            "tokens": tok_lines(doc),
            "ents_out": [[e.start, e.end, e.label_] for e in doc.ents],
            "sents": [[s.start, s.end] for s in doc.sents] if doc.has_annotation("SENT_START") else None,
            "spans": [[s.start, s.end, s.text, s.start_char, s.end_char]
                      for s in [doc[0:len(doc)]]],
        }
        cases.append(case)

    w(f"{OUT_CORE}/docs.json", cases)


if __name__ == "__main__":
    str_hashes()
    model_strings()
    vocab_state()
    str_predicates()
    lexemes()
    morph_cases()
    tag_map()
    docs()
    print("all fixtures generated")
