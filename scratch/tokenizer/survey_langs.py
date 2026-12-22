"""Survey all spacy.lang languages (roadmap item 10, step 1).

Classifies each language code into:
  (a) rule-tokenizer language (Defaults compose prefix/suffix/infix regexes +
      exceptions from data) -> handled via generation
  (b) custom tokenizer logic (custom Tokenizer subclass / create_tokenizer /
      Defaults method overrides in code)
  (c) external-dependency language (spaCy raises on spacy.blank(code)) ->
      excluded from support
"""
import importlib
import inspect
import json
import os
import pkgutil
import traceback

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
import spacy.util
import spacy.lang
from spacy.tokenizer import Tokenizer

LANG_DIR = os.path.dirname(spacy.lang.__file__)
BASE_TOK = Tokenizer

codes = sorted(
    name
    for _, name, ispkg in pkgutil.iter_modules([LANG_DIR])
    if ispkg or os.path.isdir(os.path.join(LANG_DIR, name))
)

results = {}
for code in codes:
    entry = {"code": code}
    mod = None
    try:
        mod = importlib.import_module(f"spacy.lang.{code}")
    except Exception as e:
        entry["module_import"] = f"ERROR: {type(e).__name__}: {e}"
        results[code] = entry
        continue
    entry["module_import"] = "ok"

    # Custom logic detection (before blank(), which may raise on deps).
    entry["all_attr_names"] = [
        n for n in dir(mod) if not n.startswith("__")
    ]
    custom = []
    try:
        cls = spacy.util.get_lang_class(code)
        d = cls.Defaults
        # Any Defaults method overridden relative to Language.Defaults?
        overridden = []
        for name, member in inspect.getmembers(d, inspect.isfunction):
            base = getattr(Language.Defaults, name, None)
            if base is not None and member.__func__ is not base:
                overridden.append(name)
        # New attrs (e.g. custom class attributes) on Defaults vs base.
        base_attr_set = set(vars(Language.Defaults))
        extra_attrs = [n for n in vars(d) if n not in base_attr_set and not n.startswith("__")]
        entry["defaults_overridden"] = overridden
        entry["defaults_extra_attrs"] = extra_attrs
        if overridden or extra_attrs:
            custom.append("defaults:" + ",".join(overridden + extra_attrs))
    except Exception as e:
        entry["defaults_probe"] = f"ERROR: {type(e).__name__}: {e}"

    # Try to build a blank pipeline (external deps raise here).
    try:
        nlp = spacy.blank(code)
        entry["blank"] = "ok"
        entry["tokenizer_class"] = type(nlp.tokenizer).__name__
        entry["tokenizer_module"] = type(nlp.tokenizer).__module__
        if type(nlp.tokenizer) is not BASE_TOK:
            custom.append(f"tokenizer_class={type(nlp.tokenizer).__module__}.{type(nlp.tokenizer).__name__}")
        tok = nlp.tokenizer
        entry["tokenizer_config"] = dict(nlp.config["nlp"]["tokenizer"])
        d = nlp.Defaults
        rules = getattr(tok, "rules", None)
        entry["n_exceptions"] = len(rules) if rules is not None else None
        ps = getattr(tok, "prefix_search", None)
        entry["has_prefix_re"] = ps is not None
        tm = getattr(tok, "token_match", None)
        if tm is None:
            entry["token_match"] = None
        else:
            pat = getattr(tm, "pattern", None)
            entry["token_match"] = pat if pat is not None else repr(tm)
        entry["url_match_present"] = bool(getattr(tok, "url_match", None))
        entry["faster_heuristics"] = getattr(tok, "faster_heuristics", None)
        entry["custom_flags"] = custom
        # stop words
        try:
            sw_mod = importlib.import_module(f"spacy.lang.{code}.stop_words")
            sw = getattr(sw_mod, "STOP_WORDS", None)
            entry["n_stop_words"] = len(sw) if sw is not None else None
        except Exception:
            entry["n_stop_words"] = None
        # lex_attrs presence
        try:
            la = importlib.import_module(f"spacy.lang.{code}.lex_attrs")
            entry["lex_attrs"] = [
                n for n in dir(la) if n.startswith("is_") or n in ("like_num",)
            ]
        except Exception:
            entry["lex_attrs"] = None
        # defaults create_tokenizer override check
        tok_create = getattr(type(nlp.tokenizer), "from_..", None)
    except Exception as e:
        entry["blank"] = f"ERROR: {type(e).__name__}: {str(e)[:200]}"
        entry["blank_tb"] = traceback.format_exc().splitlines()[-3:-1]
        entry["custom_flags"] = custom
        entry["n_exceptions"] = None
        entry["n_stop_words"] = None
        entry["lex_attrs"] = None
    results[code] = entry

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "survey_langs.json")
with open(out, "w", encoding="utf8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, sort_keys=True)

print(f"{'code':6} {'blank':8} {'tokclass':22} {'n_exc':>6} {'n_stop':>6}  custom")
for code, e in results.items():
    blank = e.get("blank", e.get("module_import", "?"))
    tokc = e.get("tokenizer_class", "-")
    if blank.startswith("ERROR"):
        tokc = "-"
    n_exc = e.get("n_exceptions")
    n_exc = "-" if n_exc is None else n_exc
    n_sw = e.get("n_stop_words")
    n_sw = "-" if n_sw is None else n_sw
    flags = ",".join(e.get("custom_flags", []))
    over = ",".join(e.get("defaults_overridden", []))
    extra = ",".join(e.get("defaults_extra_attrs", []))
    if over or extra:
        flags += f" [overridden={over}] [extra={extra}]"
    print(f"{code:6} {blank[:8]:8} {tokc:22} {n_exc!s:>6} {n_sw!s:>6}  {flags}")
print("\nwrote", out)
