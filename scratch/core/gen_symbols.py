# Generates crates/spacy-strings/src/symbols.rs from the installed spaCy
# v3.8.21 symbol table (spacy.symbols.IDS, verified == spacy/symbols.pyx +
# symbols.pxd enumeration order 0..456).
#
# Run: /Users/sienna/Development/spacy-rs/.venv/bin/python -I gen_symbols.py
import json
import sys

from spacy.symbols import IDS
import spacy  # noqa: E402assert spacy.__version__ == "3.8.21", (    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}")
items = sorted(IDS.items(), key=lambda kv: kv[1])
assert [i for _, i in items] == list(range(len(items))), "IDs must be 0..N contiguous"
names = [n for n, _ in items]

out = []
out.append("//! Generated from spaCy v3.8.21 `spacy/symbols.pyx` IDS table by")
out.append("//! scratch/core/gen_symbols.py. Do not edit by hand.")
out.append("//!")
out.append("//! Reserved symbol names with fixed IDs (0..%d). `StringStore` maps these" % (len(names) - 1))
out.append("//! strings to their fixed IDs instead of their murmurhash values.")
out.append("")
out.append("/// Symbol names indexed by symbol ID (0..456). Port of")
out.append("/// `spacy.symbols.NAMES` / `spacy/symbols.pyx`.")
out.append("pub static SYMBOL_NAMES: [&str; %d] = [" % len(names))
for n in names:
    # Rust string literal escaping: only \, ", and control chars occur in the
    # table (there are none), so simple escaping suffices.
    esc = n.replace("\\", "\\\\").replace('"', '\\"')
    out.append('    "%s",' % esc)
out.append("];")
out.append("")
out.append("/// Look up a reserved symbol ID by name. Port of `spacy.symbols.IDS.get`.")
out.append("pub fn symbol_id(name: &str) -> Option<u64> {")
out.append("    let idx = SYMBOL_NAMES.iter().position(|&s| s == name)?;")
out.append("    Some(idx as u64)")
out.append("}")
out.append("")

dst = "/Users/sienna/Development/spacy-rs/crates/spacy-strings/src/symbols.rs"
with open(dst, "w", encoding="utf8") as f:
    f.write("\n".join(out))
print("wrote", dst, "entries:", len(names))

# sanity: dump a few for the report
print(json.dumps({n: i for n, i in items if n in ("", "NOUN", "ORTH", "_", "acl", "MORPH")}))
