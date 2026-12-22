"""Generate per-language tokenizer rule data (spaCy v3.8.21, vendored
submodule) for the spacy-tokenizer crate.

For every rule-tokenizer language (spacy.blank(code) works without optional
external tokenizer deps and the tokenizer is spacy.tokenizer.Tokenizer), dumps:
  - Defaults.prefixes/suffixes/infixes (exact post-substitution piece strings)
  - Defaults.token_match / url_match  (full compiled pattern strings)
  - nlp.tokenizer.rules               (TOKENIZER_EXCEPTIONS, ORTH/NORM only)
  - Defaults.stop_words               (sorted)
  - lang/<code>/lex_attrs.py module-level string collections (like_num data)

Output:
  crates/spacy-tokenizer/src/data/lang/<code>.json   (one file per language)
  crates/spacy-tokenizer/src/lang_gen.rs             (generated include_str! registry)

en is NOT re-dumped (its three data files + en::rules() stay byte-identical).
zh is a custom tokenizer (ChineseTokenizer, segmenter=char): its JSON carries
stop words + like_num data only ("custom": "zh_char"); no regexes/exceptions.
Excluded languages (external deps): ja, ko, th, vi.
"""
import importlib
import inspect
import json
import os
import pkgutil

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
import spacy.util
import spacy.lang
from spacy.symbols import NORM, ORTH
from spacy.tokenizer import Tokenizer

SCRATCH = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.abspath(os.path.join(SCRATCH, "..", "..", "crates", "spacy-tokenizer"))
DATA_DIR = os.path.join(CRATE, "src", "data", "lang")
GEN_RS = os.path.join(CRATE, "src", "lang_gen.rs")
os.makedirs(DATA_DIR, exist_ok=True)

EXCLUDED = {
    "ja": "sudachipy/SudachiDict missing",
    "ko": "mecab-ko + mecab-ko-dic + natto-py missing",
    "th": "pythainlp missing",
    "vi": "pyvi missing",
}
CUSTOM = {"zh": "zh_char"}  # ChineseTokenizer, segmenter="char"

LANG_DIR = os.path.dirname(spacy.lang.__file__)
codes = sorted(
    name for _, name, ispkg in pkgutil.iter_modules([LANG_DIR])
    if os.path.isdir(os.path.join(LANG_DIR, name))
)

ORTH_ID = ORTH  # 65
NORM_ID = NORM  # 67


def pattern_of(compiled):
    """`.pattern` of a compiled regex or of a `.match`/`.search` bound method
    (BaseDefaults stores URL_MATCH = re.compile(...).match)."""
    if compiled is None:
        return None
    pat = getattr(compiled, "pattern", None)
    if pat is not None:
        return pat
    return compiled.__self__.pattern


def like_num_vars(code):
    """All module-level private string collections from lang/<code>/lex_attrs.py
    (num words, ordinal words, ordinal endings, ...)."""
    try:
        mod = importlib.import_module(f"spacy.lang.{code}.lex_attrs")
    except ImportError:
        return None
    out = {}
    for name, value in sorted(vars(mod).items()):
        if not name.startswith("_"):
            continue
        if isinstance(value, (set, frozenset, list, tuple)):
            items = list(value)
            if items and all(isinstance(x, str) for x in items):
                out[name.lstrip("_")] = sorted(set(items))
    return out or None


def dump_language(code):
    entry = {"code": code}
    if code in CUSTOM:
        entry["custom"] = CUSTOM[code]
        nlp = spacy.blank(code)
        # zh: ChineseTokenizer has no rules/regexes at all.
        assert type(nlp.tokenizer).__name__ == "ChineseTokenizer"
        entry["prefixes"] = []
        entry["suffixes"] = []
        entry["infixes"] = []
        entry["token_match"] = None
        entry["url_match"] = None
        entry["exceptions"] = {}
    else:
        nlp = spacy.blank(code)
        assert isinstance(nlp.tokenizer, Tokenizer), code
        d = nlp.Defaults
        for attr in ("prefixes", "suffixes", "infixes"):
            pieces = getattr(d, attr)
            if pieces is None:
                pieces = []
            assert all(isinstance(p, str) for p in pieces), (code, attr)
            entry[attr] = list(pieces)
        entry["token_match"] = pattern_of(d.token_match)
        entry["url_match"] = pattern_of(d.url_match)

        # Final tokenizer exceptions (post update_exc/expand_exc at import).
        rules = nlp.tokenizer.rules
        exc = {}
        for key, specs in rules.items():
            seq = []
            for spec in specs:
                keys = set(spec.keys())
                assert keys <= {ORTH_ID, NORM_ID}, (code, key, spec)
                seq.append([spec[ORTH_ID], spec.get(NORM_ID)])
            exc[key] = seq
        entry["exceptions"] = exc

    entry["stop_words"] = sorted(nlp.Defaults.stop_words)
    ln = like_num_vars(code)
    entry["like_num"] = ln

    out = os.path.join(DATA_DIR, f"{code}.json")
    with open(out, "w", encoding="utf8") as f:
        json.dump(entry, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return entry


entries = []
for code in codes:
    if code in EXCLUDED:
        print(f"{code:6} EXCLUDED ({EXCLUDED[code]})")
        continue
    e = dump_language(code)
    entries.append(e)
    print(
        f"{code:6} ok  exc={len(e.get('exceptions', {})):>5} "
        f"pre={len(e['prefixes']):>2} suf={len(e['suffixes']):>2} "
        f"infix={len(e['infixes']):>2} stop={len(e['stop_words']):>4} "
        f"tm={'Y' if e['token_match'] else '-'} "
        f"um={'Y' if e['url_match'] else '-'} "
        f"ln={'Y' if e['like_num'] else '-'}"
    )

entries.sort(key=lambda e: e["code"])
assert entries and entries[-1]["code"] == "zh", "zh must sort last for the en fallback comment"

# -- generated Rust registry -------------------------------------------------
lines = [
    "// @generated by scratch/tokenizer/gen_lang_data.py from spaCy v3.8.21",
    "// (vendored submodule) — do not edit by hand.",
    "/// (language code, embedded JSON data) pairs, sorted by code.",
    "pub static LANG_DATA: &[(&str, &str)] = &[",
]
for e in entries:
    lines.append(f'    ("{e["code"]}", include_str!("data/lang/{e["code"]}.json")),')
lines.append("];")
lines.append("")
lines.append("/// All supported language codes, sorted ascending.")
lines.append("pub static SUPPORTED_CODES: &[&str] = &[")
for e in entries:
    lines.append(f'    "{e["code"]}",')
lines.append("];")
lines.append("")
with open(GEN_RS, "w", encoding="utf8") as f:
    f.write("\n".join(lines))

total = sum(os.path.getsize(os.path.join(DATA_DIR, f"{e['code']}.json")) for e in entries)
print(f"\n{len(entries)} languages; data total: {total/1024:.0f} KiB -> {DATA_DIR}")
print(f"registry: {GEN_RS} ({os.path.getsize(GEN_RS)/1024:.0f} KiB)")
