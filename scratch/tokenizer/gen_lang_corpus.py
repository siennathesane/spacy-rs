"""Generate the all-languages differential tokenizer corpus (spaCy v3.8.21).

Per supported language: tests/fixtures/lang/<code>.jsonl with
  {"text", "words", "spaces", "norm_overrides": {idx: norm}}
words/spaces come from nlp.tokenizer(text); norm_overrides records tokens
where token.norm_ != token.lex.norm_ (i.e. NORM specs fused by exception
tokens — the only tokenizer-driven norm channel; lex-attr norms are out of
scope for the tokenizer port).

Text mix per language:
  (a) tokenizer exception KEYS (exercises the special-case paths); all keys
      up to 350, else a deterministic stride sample + spaced keys (phrase
      matcher path) up to 150,
  (b) generic stress texts (punctuation/URLs/numbers/whitespace/control chars),
  (c) language samples built from its stop words + num words,
  (d) seeded fuzz soups over the language's own keys/stop words.

Also writes tests/lang_fixtures_gen.rs (include_str! registry).
"""
import json
import os
import random

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
import spacy.util

SCRATCH = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.abspath(os.path.join(SCRATCH, "..", "..", "crates", "spacy-tokenizer"))
DATA_DIR = os.path.join(CRATE, "src", "data", "lang")
FIX_DIR = os.path.join(CRATE, "tests", "fixtures", "lang")
GEN_RS = os.path.join(CRATE, "tests", "lang_fixtures_gen.rs")
os.makedirs(FIX_DIR, exist_ok=True)

MAX_KEYS = 350
MAX_SPACED_KEYS = 150
N_FUZZ = 100

GENERIC = [
    "",
    " ",
    "  ",
    "\n",
    "\t",
    " \n\t ",
    " ",
    "　",
    "a  b",
    "a\t\tb",
    "a\u00a0b",
    "\u00a0 tight\u00a0space",
    "a\nb c\n\nd",
    "line1\r\nline2",
    "trailing space ",
    " leading space",
    "both  ends  ",
    " \t\n mixed ws ",
    "a\x1cb",
    "\x1c\x1d\x1e\x1f",
    "a\x85b",
    "a​b",
    "3.14",
    "3,000",
    "1.2.3.4",
    "10:30",
    "10:30:45",
    "1/2",
    "3/4 cup",
    "½ cup",
    "±5",
    "~10",
    "+42",
    "-17",
    "3+4=7",
    "1990s",
    "0x1F",
    "5km",
    "100%",
    "$100",
    "€50",
    "£3.50",
    "¥2000",
    "₹500",
    "₽400",
    "5$6",
    "$3.50,$4.20",
    "+1 (555) 123-4567",
    "555-123-4567",
    "(212) 555-0123",
    "https://www.example.com",
    "http://example.com/path?q=1&r=2",
    "https://example.com:8080/a/b?c=d#frag",
    "example.com",
    "example.co",
    "Example.COM",
    "foo-bar.example.co.uk",
    "www.example.com.",
    "Visit https://example.com today",
    "http://user:pass@example.com:8080/x",
    "ftp://files.example.org",
    "mailto:someone@example.com",
    "someone@example.com",
    "foo@bar.co.uk",
    "example.com/path#frag",
    "example.com.",
    "example.com,",
    "a.io",
    "example.c",
    "see http://x.com.",
    "localhost:5000",
    "127.0.0.1:8080",
    "email me at foo.bar@example.com please",
    "FOO@BAR.COM",
    "a@b.c",
    "/usr/local/bin/python3",
    "C:\\Program Files\\App",
    "~/Documents/file.txt",
    "path/to/file.py:42",
    "@user",
    "@user_name",
    "hi @you!",
    "#blessed",
    "#NYC2024",
    "@user.#mix",
    "real-time",
    "e-mail",
    "mother-in-law",
    "a--b",
    "a---b",
    "a-b-c-d",
    "-start",
    "end-",
    "--",
    "a - b",
    "hello—world",
    "hello — world",
    "hello–world",
    "x—",
    "—x",
    "———",
    "wait…",
    "so……",
    "………",
    "a…b",
    "…a",
    ".....",
    "..",
    "a..b",
    "a...b",
    "end.",
    ".start",
    'He said "hi" there',
    "It's 'so' \"quoted\"",
    "''",
    "\"'\"",
    "''x''",
    "\"a\"b\"c\"",
    "“curly”",
    "„low“",
    "«guillemet»",
    "《corner》",
    "「kagi」",
    "(parenthetical)",
    "[bracket]",
    "{brace}",
    "<angle>",
    "f(x)",
    "array[0]",
    "([]){}",
    ")(",
    "}{",
    "(unclosed",
    "unclosed)",
    "!!!",
    "?!",
    "…?!",
    "«»",
    "~~~",
    "-",
    "___",
    "###",
    "(((",
    ",.;:",
    "!?…",
    "؟؟",
    "¡¿",
    "wait, what?!",
    "Stop!!! Now?",
    "(like this).",
    "a, b, c",
    "one; two; three",
    "one: two",
    "Hello?World",
    "foo,bar",
    "foo;bar",
    "foo:bar",
    "foo!bar",
    "foo.bar",
    "foo,bar,baz",
    "A,B",
    ":)",
    ":-)",
    ":( :)",
    "xD",
    "XD",
    "<3",
    "^_^",
    "o.O",
    "O.o",
    "0.0",
    ";)",
    "=D",
    "¯\\_(ツ)_/¯",
    "v.v",
    "👋",
    "😀😀",
    "❤️",
    "👨‍👩‍👧",
    "你好世界",
    "中文和English混合",
    "這是測試。",
    "カタカナひらがな",
    "mixed中文text",
    "مرحبا بالعالم",
    "العربية ٣ ٤",
    "עברית",
    "Ελληνικά",
    "Русский текст",
    "_forum_user",
    "_spam_",
    "a" * 300,
    "x" * 10 + "…" + "y" * 10,
    "🙂🙂🙂",
    "hello🙂world",
    "🙂",
]

PUNCT_POOL = list(".,;:!?…'\"«»‘’“”()-[]{}<>*&@#%^~+=/\\|_-–—") + ["¡", "¿", "،", "؟", "।", "。", "、", "！"]
GLUE_POOL = ["", " ", "  ", "\n", "\t", ".", ",", "-", "'", "(", ")", ":", "…", "1", "D", "x"]
WS_CHARS = [" ", "  ", "\t", "\n", "\u00a0", " ", " "]


def build_texts(code, data):
    texts = list(GENERIC)
    keys = sorted(data.get("exceptions", {}))
    if keys:
        if len(keys) <= MAX_KEYS:
            texts += keys
        else:
            stride = len(keys) / MAX_KEYS
            texts += [keys[min(len(keys) - 1, int(i * stride))] for i in range(MAX_KEYS)]
        spaced = [k for k in keys if " " in k]
        if spaced:
            if len(spaced) <= MAX_SPACED_KEYS:
                texts += spaced
            else:
                stride = len(spaced) / MAX_SPACED_KEYS
                texts += [
                    spaced[min(len(spaced) - 1, int(i * stride))]
                    for i in range(MAX_SPACED_KEYS)
                ]

    stop = data.get("stop_words", [])
    like = data.get("like_num") or {}
    num_words = []
    for name in ("num_words", "one_to_ten", "single_num_words", "base_num_words",
                 "count_num_words", "eleven_to_beyond"):
        num_words += like.get(name, [])
    ord_words = like.get("ordinal_words", []) + like.get("ordinal_words_one_to_ten", [])

    # (c) language samples from stop words
    words = [w for w in stop if w and not any(c.isspace() for c in w)]
    for i in range(8):
        chunk = words[(i * 7) % len(words):][:7] if words else []
        if len(chunk) < 2:
            break
        phrase = " ".join(chunk)
        phrase += ["", ".", "!", "?", " …", " «", "»", ";"][i]
        texts.append(phrase)
    # num words with digits/signs
    for i in range(6):
        chunk = num_words[i::5][:5] if num_words else []
        if not chunk:
            break
        forms = [" ".join(chunk), f"+{chunk[0]}", f"{chunk[0]},000", f"{chunk[0]}-{'-'.join(chunk[1:3])}"]
        texts.append(forms[i % len(forms)])
    if ord_words:
        texts.append(" ".join(ord_words[:8]))
        texts.append(f"{ord_words[0]}, {ord_words[1] if len(ord_words) > 1 else ''}.")

    # (d) seeded fuzz
    rng = random.Random(hash(code) % (2**31))
    key_pool = [k for k in keys if 0 < len(k) <= 30]
    if len(key_pool) > 120:
        key_pool = key_pool[:: len(key_pool) // 120]
    stop_pool = words[:120]
    pools = [key_pool, stop_pool, PUNCT_POOL, GLUE_POOL]
    for _ in range(N_FUZZ):
        parts = []
        for _ in range(rng.randint(2, 9)):
            pool = rng.choice([p for p in pools if p] or [PUNCT_POOL])
            parts.append(str(rng.choice(pool)))
            parts.append(rng.choice(GLUE_POOL))
            if rng.random() < 0.25:
                parts.append(rng.choice(WS_CHARS))
        texts.append("".join(parts))

    # dedupe, bound size
    seen = set()
    out = []
    for t in texts:
        if t in seen or len(t) > 2000:
            continue
        seen.add(t)
        out.append(t)
    return out


def dump_language(code):
    with open(os.path.join(DATA_DIR, f"{code}.json"), encoding="utf8") as f:
        data = json.load(f)
    nlp = spacy.blank(code)
    tok = nlp.tokenizer
    rows = []
    for text in build_texts(code, data):
        doc = tok(text)
        words = [t.text for t in doc]
        spaces = [bool(t.whitespace_) for t in doc]
        overrides = {}
        for i, t in enumerate(doc):
            if t.norm_ != t.lex.norm_:
                overrides[str(i)] = t.norm_
        rows.append({"text": text, "words": words, "spaces": spaces, "norm_overrides": overrides})
    out = os.path.join(FIX_DIR, f"{code}.jsonl")
    with open(out, "w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


codes = sorted(
    os.path.splitext(f)[0] for f in os.listdir(DATA_DIR) if f.endswith(".json")
)
total_cases = 0
for code in codes:
    rows = dump_language(code)
    total_cases += len(rows)
    print(f"{code:6} {len(rows):>4} cases")

lines = [
    "// @generated by scratch/tokenizer/gen_lang_corpus.py from spaCy v3.8.21",
    "// (vendored submodule) — do not edit by hand.",
    "/// (language code, embedded JSONL differential corpus) pairs, sorted by code.",
    "pub static LANG_FIXTURES: &[(&str, &str)] = &[",
]
for code in codes:
    lines.append(f'    ("{code}", include_str!("fixtures/lang/{code}.jsonl")),')
lines.append("];")
lines.append("")
with open(GEN_RS, "w", encoding="utf8") as f:
    f.write("\n".join(lines))

fix_bytes = sum(os.path.getsize(os.path.join(FIX_DIR, f)) for f in os.listdir(FIX_DIR))
print(f"\n{len(codes)} languages, {total_cases} cases, fixtures {fix_bytes/1024:.0f} KiB -> {FIX_DIR}")
