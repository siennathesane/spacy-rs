"""Builds real span_ruler packages (spaCy v3.8.21, matcher mode only) and
dumps each as a committed fixture package dir plus Python's end-to-end
doc.spans / doc.ents output for replay by the Rust differential tests.

  .venv/bin/python -I scratch/textcat_spanruler_senter/dump_spanruler_pkg.py \
      crates/spacy-pipeline/tests/fixtures

Packages:
  spanruler_default_pkg   defaults (spans_key "ruler", overwrite, no ents)
  spanruler_ents_pkg      entity_ruler + span_ruler(annotate_ents, !overwrite,
                          default ents_filter = filter_chain_spans)
  spanruler_ents_overwrite_pkg  entity_ruler + span_ruler(annotate_ents,
                          overwrite=True) — ents replaced by filter(matches)
  spanruler_ents_prioritize_pkg entity_ruler + span_ruler(annotate_ents,
                          ents_filter=prioritize_existing_ents_filter)
  spanruler_filtered_pkg  spans_filter = first_longest_spans_filter
  spanruler_merge_pkg     two span_rulers writing the same spans key, the
                          second with overwrite=False (group merge path)
"""
import json
import sys
from pathlib import Path

import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

PATTERNS = [
    {"label": "GADGET", "pattern": "Apple Watch"},
    {"label": "ORG", "pattern": [{"lower": "apple"}]},
    {"label": "ORG", "pattern": [{"lower": "acer"}]},
    {"label": "PERSON", "pattern": "Dr. Smith", "id": "smith-full"},
    {"label": "PERSON", "pattern": "Smith", "id": "smith-last"},
    {"label": "CITY1", "pattern": "New York"},
    {"label": "CITY2", "pattern": "York City"},
    {"label": "CITY3", "pattern": "New York City"},
    {"label": "GREET", "pattern": "hello world"},
    {"label": "GREET", "pattern": "hello world"},
    {"label": "GREET2", "pattern": "hello world"},
    {"label": "PH", "pattern": "iPhone 15"},
]

PROBE = [
    "Apple Watch is great. I love my Apple watch.",
    "Dr. Smith went to New York City.",
    "hello world hello world",
    "",
    "The iPhone 15 ships today; Acer too.",
    "York City and New York",
    "Smith",
]

ENTS_PATTERNS = [
    {"label": "ENT_ORG", "pattern": "Acer"},
    {"label": "ENT_GADGET", "pattern": [{"lower": "apple"}, {"orth": "Watch"}]},
]

PROBE_ENTS = [
    "Dr. Smith met Acer at the Apple Watch launch.",
    "Acer and Apple Watch and Smith.",
    "",
]


def group_snapshot(doc, keys):
    out = {}
    for key in keys:
        group = doc.spans.get(key)
        if group is None:
            out[key] = None
        else:
            out[key] = [
                {
                    "start": s.start,
                    "end": s.end,
                    "label": s.label_,
                    "id": s.id_,
                    "start_char": s.start_char,
                    "end_char": s.end_char,
                }
                for s in group
            ]
    return out


def ents_snapshot(doc):
    return [
        {
            "start": e.start,
            "end": e.end,
            "start_char": e.start_char,
            "end_char": e.end_char,
            "label": e.label_,
        }
        for e in doc.ents
    ]


def dump(name, add_pipes, texts, span_keys, pipe_patterns=None):
    nlp = spacy.blank("en")
    for factory, name_or_cfg in add_pipes:
        if isinstance(name_or_cfg, dict):
            nlp.add_pipe(factory, config=name_or_cfg)
        else:
            nlp.add_pipe(factory, name=name_or_cfg)
    if pipe_patterns:
        for pipe_name, patterns in pipe_patterns.items():
            nlp.get_pipe(pipe_name).add_patterns(patterns)
    pkg = OUT / f"{name}_pkg"
    nlp.to_disk(str(pkg))
    nlp2 = spacy.load(str(pkg))
    docs_out = []
    for text in texts:
        doc = nlp2(text)
        entry = {
            "text": text,
            "n_tokens": len(doc),
            "spans": group_snapshot(doc, span_keys),
            "ents": ents_snapshot(doc),
        }
        docs_out.append(entry)
    entry = {
        "spacy_version": spacy.__version__,
        "docs": docs_out,
        "span_keys": span_keys,
        "pipeline": list(nlp2.pipe_names),
    }
    with open(OUT / f"{name}_expected.json", "w") as f:
        json.dump(entry, f, indent=1)
    print(f"{name}: pipeline={entry['pipeline']}")
    for d in docs_out[:2]:
        print("   ", json.dumps(d)[:180])


# --- 1. defaults --------------------------------------------------------------
dump(
    "spanruler_default",
    [("span_ruler", {})],
    PROBE,
    ["ruler"],
    pipe_patterns={"span_ruler": PATTERNS},
)

# --- 2. annotate_ents, keep existing ents (overwrite=False) -------------------
dump(
    "spanruler_ents",
    [
        ("entity_ruler", {}),
        (
            "span_ruler",
            {
                "annotate_ents": True,
                "overwrite": False,
                "spans_key": "sc",
            },
        ),
    ],
    PROBE_ENTS,
    ["sc"],
    pipe_patterns={
        "entity_ruler": ENTS_PATTERNS,
        "span_ruler": PATTERNS,
    },
)

# --- 3. annotate_ents with overwrite=True -------------------------------------
dump(
    "spanruler_ents_overwrite",
    [
        ("entity_ruler", {}),
        (
            "span_ruler",
            {
                "annotate_ents": True,
                "overwrite": True,
                "spans_key": "sc",
            },
        ),
    ],
    PROBE_ENTS,
    ["sc"],
    pipe_patterns={
        "entity_ruler": ENTS_PATTERNS,
        "span_ruler": PATTERNS,
    },
)

# --- 4. prioritize_existing_ents_filter ents_filter ---------------------------
dump(
    "spanruler_ents_prioritize",
    [
        ("entity_ruler", {}),
        (
            "span_ruler",
            {
                "annotate_ents": True,
                "overwrite": False,
                "spans_key": "sc",
                "ents_filter": {
                    "@misc": "spacy.prioritize_existing_ents_filter.v1"
                },
            },
        ),
    ],
    PROBE_ENTS,
    ["sc"],
    pipe_patterns={
        "entity_ruler": ENTS_PATTERNS,
        "span_ruler": PATTERNS,
    },
)

# --- 5. spans_filter = first_longest_spans_filter ------------------------------
dump(
    "spanruler_filtered",
    [
        (
            "span_ruler",
            {
                "spans_key": "sc",
                "spans_filter": {
                    "@misc": "spacy.first_longest_spans_filter.v1"
                },
            },
        ),
    ],
    PROBE,
    ["sc"],
    pipe_patterns={"span_ruler": PATTERNS},
)

# --- 6. two rulers merging one spans key ---------------------------------------
nlp = spacy.blank("en")
nlp.add_pipe("span_ruler", name="ruler_a", config={"spans_key": "sc"})
nlp.add_pipe(
    "span_ruler",
    name="ruler_b",
    config={
        "spans_key": "sc",
        "overwrite": False,
    },
)
# re-add patterns per component: add_pipe with patterns=None initializes with
# no patterns; add them explicitly before saving
nlp.get_pipe("ruler_a").add_patterns(
    [
        {"label": "CITY1", "pattern": "New York"},
        {"label": "GREET", "pattern": "hello world"},
    ]
)
nlp.get_pipe("ruler_b").add_patterns(
    [
        {"label": "CITY2", "pattern": "York City"},
        {"label": "CITY3", "pattern": "New York City"},
        {"label": "GREET", "pattern": "hello world"},
    ]
)
pkg = OUT / "spanruler_merge_pkg"
nlp.to_disk(str(pkg))
nlp2 = spacy.load(str(pkg))
docs_out = []
for text in PROBE:
    doc = nlp2(text)
    docs_out.append(
        {
            "text": text,
            "n_tokens": len(doc),
            "spans": group_snapshot(doc, ["sc"]),
            "ents": ents_snapshot(doc),
        }
    )
entry = {
    "spacy_version": spacy.__version__,
    "docs": docs_out,
    "span_keys": ["sc"],
    "pipeline": list(nlp2.pipe_names),
}
with open(OUT / "spanruler_merge_expected.json", "w") as f:
    json.dump(entry, f, indent=1)
print(f"spanruler_merge: pipeline={entry['pipeline']}")
print("done")
