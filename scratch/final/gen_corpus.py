"""Ground-truth generator for the final roadmap differential tests.

Builds, with the pinned Python spaCy (3.8.21) + en_core_web_sm-3.8.0:
  corpus50.jsonl          — 50 texts (the batching corpus)
  gold50.spacy            — DocBin gold corpus (sm-parsed docs, store_user_data)
  pipe50_python.jsonl     — per-doc parity JSON for the 50 texts (nlp.pipe)
  evaluate_python.json    — nlp.evaluate(examples) scores on the gold corpus
  disable_python.json     — disable/enable probe outputs (tags/ents)
  explain_python.json     — tokenizer.explain rows for the explain probe texts

Version-pinned asserts throughout. Run:
  .venv/bin/python -I scratch/final/gen_corpus.py
"""
import json
import os
import sys
from pathlib import Path

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / ".venv" / "lib" / "python3.12" / "site-packages"
MODEL = SITE / "en_core_web_sm" / "en_core_web_sm-3.8.0"
OUT = Path(__file__).resolve().parent


def doc_to_json(doc):
    """The parity schema of scratch/pipeline/parity.py / the Rust CLI."""
    try:
        sents = [{"start": s.start_char, "end": s.end_char} for s in doc.sents]
    except (NotImplementedError, ValueError):
        sents = None
    out = {
        "text": doc.text,
        "tokens": [],
        "ents": [
            {"start": e.start_char, "end": e.end_char, "label": e.label_}
            for e in doc.ents
        ],
        "cats": dict(doc.cats),
    }
    if sents is not None:
        out["sents"] = sents
    for i, t in enumerate(doc):
        out["tokens"].append({
            "i": i,
            "text": t.text,
            "text_with_ws": t.text_with_ws,
            "whitespace_": t.whitespace_,
            "start": t.idx,
            "end": t.idx + len(t.text),
            "tag_": t.tag_,
            "pos_": t.pos_,
            "lemma_": t.lemma_,
            "morph_": str(t.morph),
            "dep_": t.dep_,
            "head": t.head.i,
            "is_sent_start": t.is_sent_start,
            "ent_iob_": t.ent_iob_,
            "ent_type_": t.ent_type_,
        })
    return out


nlp = spacy.load(str(MODEL))
assert nlp.meta["name"] == "core_web_sm" and nlp.meta["version"] == "3.8.0"

# ---------------------------------------------------------------------------
# 50-doc batching corpus: short/long, empty, whitespace-only, unicode,
# entities, numbers, URLs — deterministic order.
# ---------------------------------------------------------------------------
BASE = [
    "Hello world. This is a test of the spacy-rs port.",
    "Apple is looking at buying U.K. startup for $1 billion. Tim Cook said so.",
    "Dr. Smith went to Washington on Tuesday, Jan. 3rd, 2023 at 5 p.m.",
    "The quick brown fox jumps over the lazy dog. It was recorded in Berlin.",
    "She sells seashells by the seashore; the shells she sells are surely seashells.",
    "I can't believe it's not butter! Y'all won't regret it.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "Apple is looking at buying U.K. startup for $1 billion. Steve Jobs said: "
    "\"I'm very excited about this deal!\" The deal, which was signed on Jan. 27, "
    "2024, will close by March in San Francisco. Dr. Smith and Ms. Johnson don't "
    "believe it'll cost $3.50 more; they're wrong, aren't they?",
    "",
    "   ",
    "The U.S. presidential election of 1860 was held on November 6, 1860. "
    "Abraham Lincoln defeated John C. Breckinridge, Stephen A. Douglas, and "
    "John Bell with 59.4% of the electoral vote.",
    "Email test@example.com and URL https://example.com/path?q=1&lang=en in text.",
    "\u00a0 NBSP and\u00a0tight\u00a0spaces ,,, \n broken",
    "emoji \U0001F600 test and CJK \u4e2d\u6587\u6d4b\u8bd5 and Russian \u0442\u0435\u0441\u0442",
    "(parenthetical) [bracketed] {braced} 'quoted' \"dq\" \u2018sq\u2019",
    "one",
    "Google, headquartered in Mountain View, unveiled the new Android phone at "
    "the Consumer Electronic Show. Sundar Pichai said in his keynote that "
    "users love their new Android phones.",
    "The Gorilla Foundation said Koko the gorilla, who mastered sign language, "
    "has died at 44. Koko was born at the San Francisco Zoo in 1971.",
    "Facebook Inc. is now called Meta Platforms Inc., or Meta for short. "
    "Mark Zuckerberg announced the change at the company's Connect conference "
    "on Oct. 28, 2021.",
    "The Amazon rainforest produces about 6% of the world's oxygen. "
    "It spans 5.5 million square kilometers across nine countries in South America.",
    "Researchers at MIT and Stanford University published a paper in Nature "
    "on March 15, 2022 about quantum computing breakthroughs.",
    "Tesla stock rose 12.5% to $1,024.50 on Nasdaq after Elon Musk tweeted "
    "about the Cybertruck production timeline.",
    "The 2020 Summer Olympics, held in Tokyo, Japan in 2021, cost approximately "
    "$15.4 billion, making them the most expensive Olympics on record.",
    "Dr. Angela Merkel, Chancellor of Germany from 2005 to 2021, was born in "
    "Hamburg, West Germany, on July 17, 1954.",
    "The Louvre Museum in Paris, France houses the Mona Lisa, painted by "
    "Leonardo da Vinci in the early 16th century.",
    "Microsoft Corporation acquired GitHub for $7.5 billion in stock in June "
    "2018; Satya Nadella called it a natural next step.",
    "The Great Barrier Reef, off the coast of Queensland, Australia, stretches "
    "over 2,300 kilometers and is visible from outer space.",
    "On December 26, 2004, an earthquake in the Indian Ocean triggered a tsunami "
    "that affected fourteen countries, including Indonesia, Sri Lanka, and Thailand.",
    "J.K. Rowling's Harry Potter and the Philosopher's Stone was published on "
    "June 26, 1997 by Bloomsbury in London.",
    "The Trans-Siberian Railway runs from Moscow to Vladivostok, covering "
    "9,289 kilometers and crossing eight time zones.",
    "Netflix announced in January 2023 that it would end DVD rentals; the "
    "final DVDs shipped on September 29, 2023 from their Fremont, California hub.",
    "Pride and Prejudice, written by Jane Austen, was first published in "
    "1813 and sold over 20 million copies worldwide.",
    "The Hubble Space Telescope, launched on April 24, 1990 aboard Space "
    "Shuttle Discovery, orbits Earth at about 547 kilometers altitude.",
    "Zoom Video Communications grew from 10 million to 300 million daily "
    "meeting participants between December 2019 and April 2020.",
    "Barack Obama was born on August 4, 1961, in Honolulu, Hawaii, and served "
    "as the 44th President of the United States from 2009 to 2017.",
    "The Chanel No. 5 perfume was created by Ernest Beaux in 1921 for Coco "
    "Chanel in Paris.",
    "Norway, Sweden, and Finland all rank in the top ten of the World "
    "Happiness Report 2023; Finland has held first place for six consecutive years.",
    "The Doomsday Clock, maintained by the Bulletin of the Atomic Scientists "
    "since 1947, was set to 90 seconds to midnight in January 2023.",
    "Toyota Motor Corporation recalled 2.3 million vehicles in January 2010 "
    "due to sticking accelerator pedals.",
    "The Suez Canal, opened in November 1869, connects the Mediterranean Sea "
    "to the Red Sea through Egypt and handles about 12% of global trade.",
    "Vincent van Gogh painted The Starry Night in June 1889 while staying at "
    "the Saint-Paul-de-Mausole asylum in Saint-Remy-de-Provence, France.",
    "The Barbie movie, directed by Greta Gerwig, grossed over $1.4 billion "
    "worldwide after its July 21, 2023 release by Warner Bros.",
    "In 1969, Neil Armstrong and Buzz Aldrin walked on the Moon during the "
    "Apollo 11 mission while Michael Collins orbited above.",
    "The World Health Organization declared COVID-19 a pandemic on March 11, "
    "2020; the first vaccines were authorized in December 2020.",
    "Angela Rayner, Keir Starmer, and Rachel Reeves lead the UK Labour Party "
    "after the July 2024 general election in London.",
    "The Ethereum blockchain switched from proof-of-work to proof-of-stake "
    "on September 15, 2022, reducing its energy consumption by 99.95%.",
    "Mount Everest, first summited by Edmund Hillary and Tenzing Norgay on "
    "May 29, 1953, stands 8,848.86 meters tall on the China-Nepal border.",
    "The iPhone was announced by Steve Jobs on January 9, 2007, at the "
    "Macworld Conference & Expo in San Francisco, and released June 29, 2007.",
    "OPEC members, led by Saudi Arabia, agreed in October 2022 to cut oil "
    "production by 2 million barrels per day starting in November.",
    "a\n\nb\n\t c",
]
assert len(BASE) == 50, len(BASE)

TEXTS = BASE
with open(OUT / "corpus50.jsonl", "w") as f:
    for t in TEXTS:
        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# gold corpus (DocBin of sm-parsed docs) + python pipe parity JSON
# ---------------------------------------------------------------------------
docs = list(nlp.pipe(TEXTS))
db = spacy.tokens.DocBin(store_user_data=True)
for d in docs:
    db.add(d)
db.to_disk(str(OUT / "gold50.spacy"))

with open(OUT / "pipe50_python.jsonl", "w") as f:
    for d in docs:
        f.write(json.dumps(doc_to_json(d), ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# python evaluate reference (Language.evaluate semantics)
# ---------------------------------------------------------------------------
from spacy.training import Example  # noqa: E402

gold_docs = list(db.get_docs(nlp.vocab))
examples = [Example(nlp.make_doc(d.text), d) for d in gold_docs]
res = nlp.evaluate(examples, batch_size=8)
res.pop("speed", None)  # wall-clock dependent; not comparable
with open(OUT / "evaluate_python.json", "w") as f:
    json.dump(res, f, indent=1, sort_keys=False)

# ---------------------------------------------------------------------------
# disable / enable / select_pipes probes
# ---------------------------------------------------------------------------
probe_texts = [
    "Apple is looking at buying U.K. startup for $1 billion. Tim Cook said so.",
    "Dr. Smith went to Washington on Tuesday, Jan. 3rd, 2023 at 5 p.m.",
    "I can't believe it's not butter!",
]
probe = {}

# 1. disable ner -> ents empty, tags still present
nlp1 = spacy.load(str(MODEL))
nlp1.disable_pipe("ner")
docs1 = list(nlp1.pipe(probe_texts))
probe["disable_ner"] = {
    "disabled": list(nlp1.disabled),
    "pipe_names": list(nlp1.pipe_names),
    "docs": [
        {"ents": [[e.start_char, e.end_char, e.label_] for e in d.ents],
         "tags": [t.tag_ for t in d],
         "pos": [t.pos_ for t in d]}
        for d in docs1
    ],
}
nlp1.enable_pipe("ner")
docs1b = list(nlp1.pipe(probe_texts))
probe["re_enable_ner"] = {
    "disabled": list(nlp1.disabled),
    "docs": [
        {"ents": [[e.start_char, e.end_char, e.label_] for e in d.ents]}
        for d in docs1b
    ],
}

# 2. disable tok2vec -> tagger still runs over the zero tensor (E954-free)
nlp2 = spacy.load(str(MODEL))
nlp2.disable_pipe("tok2vec")
docs2 = list(nlp2.pipe(probe_texts))
probe["disable_tok2vec"] = {
    "docs": [{"tags": [t.tag_ for t in d], "pos": [t.pos_ for t in d]} for d in docs2],
}

# 3. select_pipes context manager (restore on exit)
nlp3 = spacy.load(str(MODEL))
with nlp3.select_pipes(disable=["ner", "lemmatizer"]):
    inside_disabled = list(nlp3.disabled)
    docs3 = list(nlp3.pipe(probe_texts[:1]))
after_disabled = list(nlp3.disabled)
probe["select_pipes"] = {
    "inside_disabled": inside_disabled,
    "after_disabled": after_disabled,
    "doc_inside": {
        "ents": [[e.start_char, e.end_char, e.label_] for e in docs3[0].ents],
        "lemmas": [t.lemma_ for t in docs3[0]],
    },
}

# 4. select_pipes(enable=...) disables everything else
nlp4 = spacy.load(str(MODEL))
with nlp4.select_pipes(enable=["ner"]):
    probe["select_enable"] = {"disabled": list(nlp4.disabled)}

# 5. select_pipes(disable=..., enable=...) conflict -> E992
nlp5 = spacy.load(str(MODEL))
try:
    nlp5.select_pipes(disable=["ner"], enable=["tagger"])
    probe["select_conflict"] = {"error": None}
except ValueError as e:
    probe["select_conflict"] = {"error": str(e)[:120]}

# 6. disable_pipe unknown -> E001
try:
    nlp5.disable_pipe("nope")
    probe["disable_unknown"] = {"error": None}
except ValueError as e:
    probe["disable_unknown"] = {"error": str(e)[:120]}

# 7. select_pipes() with neither arg -> E991
try:
    nlp5.select_pipes()
    probe["select_noargs"] = {"error": None}
except ValueError as e:
    probe["select_noargs"] = {"error": str(e)[:120]}

with open(OUT / "disable_python.json", "w") as f:
    json.dump(probe, f, indent=1)

# ---------------------------------------------------------------------------
# tokenizer.explain probes (model tokenizer + blank("en") tokenizer)
# ---------------------------------------------------------------------------
EXPLAIN_TEXTS = [
    "I can't believe it's not butter! Y'all won't regret it.",
    "U.S.A. e.g. Dr. Smith Jr. said 3.14 is approx. 3; isn't it?",
    "Jan. 27th, $3.50 (parenthetical) [bracketed] {braced} 'quoted' \"dq\"",
    "The deal, which was signed on Jan. 27, 2024, will close by March in San Francisco.",
    "   a\n\nb\n\t c   ",
    "emoji \U0001F600 test and CJK \u4e2d\u6587 and \u00a0 NBSP",
    "https://example.com/path?q=1&lang=en is a URL, mail test@example.com too.",
    "don't won't can't shouldn't y'all",
    "",
]
explain = {"model": [], "blank_en": []}
for t in EXPLAIN_TEXTS:
    rows = [(p, tok) for p, tok in nlp.tokenizer.explain(t)]
    explain["model"].append(rows)
blank_en = spacy.blank("en")
for t in EXPLAIN_TEXTS:
    explain["blank_en"].append([(p, tok) for p, tok in blank_en.tokenizer.explain(t)])

with open(OUT / "explain_python.json", "w") as f:
    json.dump(explain, f, indent=1)

print("ground truth written to", OUT)
print("corpus docs:", len(docs), "gold:", len(gold_docs))
