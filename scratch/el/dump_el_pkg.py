"""Builds real trained EntityLinker packages (spaCy 3.8.21) over a toy KB,
dumps each as a committed fixture package dir, and records Python's predict
output (final kb_ids, per-entity candidates, sentence encodings, combined
scores) for replay by the Rust differential tests.

  .venv/bin/python -I scratch/el/dump_el_pkg.py <out-dir>

Writes under <out-dir>:
  el_pkg/            + el_expected.json   (defaults: incl_prior, incl_context,
                                            n_sents=0, threshold=None)
  el_np_pkg/         + el_np_expected.json (incl_prior=False, n_sents=1,
                                            incl_context=True)
  el_thresh_pkg/     + el_thresh_expected.json (incl_context=False,
                                            threshold=0.55)
  kb_direct/         raw add_entity/add_alias KB to_disk (vectors table has
                     exactly nr_entities rows)
  kb_roundtrip/      package KB from_disk -> to_disk (the from_disk path
                     allocates nr_entities+1 vector rows, so this file is
                     LONGER than the shipped one by one zero row)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

from spacy.kb import InMemoryLookupKB  # noqa: E402
from spacy.training import Example  # noqa: E402
from spacy.util import fix_random_seed  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

EVL = 8  # entity_vector_length

# KB entities: (id, corpus freq, random 8-dim vector; seed fixed below).
fix_random_seed(0)
ENTITY_IDS_FREQS = [
    ("Qboeing", 0.9),
    ("Qairbus", 0.85),
    ("Qapple", 0.8),
    ("Qbanana", 0.75),
    ("Qgoogle", 0.7),
    ("Qorange", 0.65),
    ("Qparis", 0.6),
    ("Qberlin", 0.55),
    ("Qamazon", 0.5),
    ("Qnile", 0.45),
]
ENTITY_VECTORS = {
    eid: [float(x) for x in np.random.rand(EVL).astype(np.float32)]
    for (eid, _) in ENTITY_IDS_FREQS
}

# alias -> [(entity id, prior prob)]; priors are DISTINCT within an alias so
# the argmax after Python's random.shuffle of the candidates is deterministic
# (the port keeps the stored order; see the el module docs).
ALIASES = {
    "Boeing": [("Qboeing", 0.80)],
    "Airbus": [("Qairbus", 0.75)],
    "Apple": [("Qapple", 0.50), ("Qorange", 0.30)],
    "Google": [("Qgoogle", 0.70)],
    "Paris": [("Qparis", 0.60), ("Qberlin", 0.15)],
    "Berlin": [("Qberlin", 0.55)],
    "Amazon": [("Qamazon", 0.45), ("Qnile", 0.30)],
    "Nile": [("Qnile", 0.40)],
    "Orange": [("Qorange", 0.35)],
    "The Nile": [("Qnile", 0.50)],
}

PATTERNS = [
    {"label": "ORG", "pattern": "Boeing"},
    {"label": "ORG", "pattern": "Airbus"},
    {"label": "ORG", "pattern": "Apple"},
    {"label": "ORG", "pattern": "Google"},
    {"label": "ORG", "pattern": "Amazon"},
    {"label": "GPE", "pattern": "Paris"},
    {"label": "GPE", "pattern": "Berlin"},
    {"label": "LOC", "pattern": "The Nile"},
    {"label": "LOC", "pattern": "Nile"},
    {"label": "DISCARD", "pattern": "Orange"},
    {"label": "PRODUCT", "pattern": "Zzzzz"},  # in KB? no: NIL via no candidates
]

TRAIN = [
    "Boeing builds jets. Airbus builds jets too.",
    "Apple hires people. Apple competes with Orange.",
    "Amazon flows through Brazil. Amazon sells books.",
    "Paris is in France. Berlin is in Germany.",
    "Zzzzz is unknown. Boeing hires people.",
    "The Nile flows north.",
    "Google hires people in Paris.",
    "Orange juice costs money.",
]

PROBE = [
    "Boeing builds jets. Airbus builds jets too.",
    "Apple hires people. Apple competes with Orange.",
    "Amazon flows through Brazil. Amazon sells books.",
    "Paris is in France. Berlin is in Germany.",
    "Zzzzz is unknown. Boeing hires people.",
    "The Nile flows north.",
    "Google hires people in Paris.",
    "Orange juice costs money.",
    "Boeing.",
    "",
]

# gold (mention surface, kb_id) per text index: first mention = the alias's
# highest-prior entity, second mention = a different entity where available
# (teaches context disambiguation).
GOLD_KB = {
    0: [("Boeing", "Qboeing"), ("Airbus", "Qairbus")],
    1: [("Apple", "Qapple"), ("Apple", "Qorange"), ("Orange", None)],
    2: [("Amazon", "Qnile"), ("Amazon", "Qamazon")],
    3: [("Paris", "Qparis"), ("Berlin", "Qberlin")],
    4: [("Zzzzz", None), ("Boeing", "Qboeing")],
    5: [("The Nile", "Qnile")],
    6: [("Google", "Qgoogle"), ("Paris", "Qberlin")],
    7: [("Orange", None)],
}

TOK2VEC_CFG = {
    "@architectures": "spacy.HashEmbedCNN.v2",
    "pretrained_vectors": None,
    "width": 16,
    "depth": 1,
    "embed_size": 1000,
    "window_size": 1,
    "maxout_pieces": 2,
    "subword_features": True,
}
EL_MODEL_CFG = {"@architectures": "spacy.EntityLinker.v2", "tok2vec": TOK2VEC_CFG}


def build_kb(vocab, entity_vector_length=EVL):
    kb = InMemoryLookupKB(vocab, entity_vector_length=entity_vector_length)
    for (eid, freq) in ENTITY_IDS_FREQS:
        kb.add_entity(eid, freq, ENTITY_VECTORS[eid])
    for (alias, cands) in ALIASES.items():
        kb.add_alias(alias, [e for (e, _) in cands], [p for (_, p) in cands])
    return kb


def make_gold(nlp, text, text_i):
    doc = nlp.make_doc(text)
    spans = []
    search_from = 0
    for (surface, kb_id) in GOLD_KB.get(text_i, []):
        slen = len(nlp.make_doc(surface))
        found = None
        for i in range(search_from, len(doc) - slen + 1):
            if doc[i : i + slen].text == surface:
                found = i
                break
        if found is None:
            continue
        search_from = found + slen
        span = spacy.tokens.Span(doc, found, found + slen, label="ORG", kb_id=kb_id or "")
        spans.append(span)
    doc.ents = spans
    return doc


def build_pipeline(el_config, el_name="entity_linker"):
    """Blank en pipeline: senter -> entity_ruler -> entity_linker."""
    fix_random_seed(0)
    nlp = spacy.blank("en")
    # the ruler first: its add_patterns phrase pass runs nlp.pipe over the
    # pattern texts, which must not hit the (still uninitialized) senter
    ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
    ruler.add_patterns(PATTERNS)
    nlp.add_pipe("senter")
    nlp.add_pipe(
        "entity_linker",
        name=el_name,
        config={
            "model": EL_MODEL_CFG,
            "labels_discard": ["DISCARD"],
            "overwrite": True,
            "use_gold_ents": True,
            "candidates_batch_size": 1,
            **el_config,
        },
    )
    return nlp


def train(nlp, kb_dir, el_name):
    from thinc.api import Adam  # noqa: E402

    kb_dir = Path(kb_dir)
    kb_dir.parent.mkdir(parents=True, exist_ok=True)

    # --- senter: sentence starts after . ! ? (same rule as the senter fixture)
    senter_examples = []
    for text in TRAIN:
        ref = nlp.make_doc(text)
        starts = [0]
        for i, token in enumerate(ref):
            if token.text in (".", "!", "?") and i + 1 < len(ref):
                starts.append(i + 1)
        for s in starts:
            ref[s].is_sent_start = True
        senter_examples.append(Example(nlp.make_doc(text), ref))
    senter = nlp.get_pipe("senter")
    senter.initialize(lambda: senter_examples, nlp=nlp)
    optimizer = Adam(0.001)
    for _ in range(40):
        losses = {}
        senter.update(senter_examples, sgd=optimizer, losses=losses)

    def train_el(nlp_, kb_loader_, examples_):
        pipe = nlp_.get_pipe(el_name)
        pipe.initialize(lambda: examples_, nlp=nlp_, kb_loader=kb_loader_)
        optimizer = Adam(0.001)
        for _ in range(30):
            losses = {}
            pipe.update(examples_, sgd=optimizer, losses=losses)
        return float(losses.get(el_name, 0.0))

    # --- entity_linker: gold ents with kb_ids + the KB file
    def kb_loader(vocab):
        kb = InMemoryLookupKB(vocab, entity_vector_length=EVL)
        kb.from_disk(str(kb_dir))
        return kb

    examples = []
    for i, text in enumerate(TRAIN):
        ref = make_gold(nlp, text, i)
        examples.append(Example(nlp.make_doc(text), ref))

    return train_el(nlp, kb_loader, examples)


def kb_entry(kb):
    """KB introspection for the candidate-source differential."""
    # freq is not exposed by the KB API; recompute from ENTITY_IDS_FREQS
    out = {
        "entity_vector_length": int(kb.entity_vector_length),
        # insertion orders (the KB file's entry/alias sections follow them;
        # the maps below are keyed for lookup convenience)
        "entity_insertion_order": [eid for (eid, _) in ENTITY_IDS_FREQS],
        "alias_insertion_order": list(ALIASES.keys()),
        "entities": {
            eid: {"freq": dict(ENTITY_IDS_FREQS)[eid], "vector": [
                float(x) for x in kb.get_vector(eid)
            ]}
            for eid in sorted(kb.get_entity_strings())
        },
        "aliases": {},
    }
    for alias in sorted(kb.get_alias_strings()):
        cands = kb.get_alias_candidates(alias)
        out["aliases"][alias] = [
            {
                "entity_": c.entity_,
                "prior_prob": float(c.prior_prob),
                "entity_freq": float(c.entity_freq),
                "entity_vector": [float(x) for x in c.entity_vector],
            }
            for c in cands
        ]
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict_detail(pipe, doc):
    """The exact EntityLinker.predict body, recording intermediates. The
    random.shuffle of the candidates is skipped in the recording (it changes
    only the candidate ORDER, and the fixture priors/sims are tie-free so the
    argmax is order-invariant)."""
    NIL = pipe.NIL
    xp = pipe.model.ops.xp
    sents_out = []
    ents_out = []
    sentences = [s for s in doc.sents]
    n_sents = pipe.n_sents
    labels_discard = set(pipe.labels_discard)
    for ent in doc.ents:
        sents = list(ent.sents)
        sent_indices = (sentences.index(sents[0]), sentences.index(sents[-1]))
        assert sent_indices[1] >= sent_indices[0] >= 0
        entry = {
            "start": ent.start,
            "end": ent.end,
            "label": ent.label_,
            "text": ent.text,
            "sent_indices": list(sent_indices),
            "candidates": [],
            "scores": None,
            "sims": None,
            "prior_probs": None,
            "sentence_encoding": None,
            "kb_id": None,
        }
        if pipe.incl_context:
            start_sentence = max(0, sent_indices[0] - n_sents)
            end_sentence = min(len(sentences) - 1, sent_indices[1] + n_sents)
            start_token = sentences[start_sentence].start
            end_token = sentences[end_sentence].end
            entry["window"] = [start_token, end_token]
            sent_doc = doc[start_token:end_token].as_doc()
            sentence_encoding = pipe.model.predict([sent_doc])[0]
            sentence_encoding_t = sentence_encoding.T
            sentence_norm = xp.linalg.norm(sentence_encoding_t)
            entry["sentence_encoding"] = [
                float(x) for x in np.asarray(sentence_encoding, dtype=np.float32).ravel()
            ]
            entry["sentence_norm"] = float(sentence_norm)
        if ent.label_ in labels_discard:
            entry["kb_id"] = NIL
            entry["path"] = "discard"
        else:
            candidates = list(pipe.kb.get_candidates(ent))
            entry["candidates"] = [
                {
                    "entity_": c.entity_,
                    "prior_prob": float(c.prior_prob),
                    "entity_freq": float(c.entity_freq),
                    "entity_vector": [float(x) for x in c.entity_vector],
                }
                for c in candidates
            ]
            if not candidates:
                entry["kb_id"] = NIL
                entry["path"] = "no_candidates"
            elif len(candidates) == 1 and pipe.threshold is None:
                entry["kb_id"] = candidates[0].entity_
                entry["path"] = "single_candidate_shortcut"
            else:
                prior_probs = xp.asarray([c.prior_prob for c in candidates])
                if not pipe.incl_prior:
                    prior_probs = xp.asarray([0.0 for _ in candidates])
                scores = prior_probs
                if pipe.incl_context:
                    entity_encodings = xp.asarray([c.entity_vector for c in candidates])
                    entity_norm = xp.linalg.norm(entity_encodings, axis=1)
                    sims = xp.dot(entity_encodings, sentence_encoding_t) / (
                        sentence_norm * entity_norm
                    )
                    scores = prior_probs + sims - (prior_probs * sims)
                    entry["sims"] = [float(x) for x in np.asarray(sims).ravel()]
                entry["prior_probs"] = [float(x) for x in np.asarray(prior_probs).ravel()]
                entry["scores"] = [float(x) for x in np.asarray(scores).ravel()]
                entry["kb_id"] = (
                    candidates[scores.argmax().item()].entity_
                    if pipe.threshold is None or scores.max() >= pipe.threshold
                    else NIL
                )
                entry["path"] = "scored"
        ents_out.append(entry)
    for s in sentences:
        sents_out.append({"start": s.start, "end": s.end})
    return ents_out, sents_out


def dump(nlp2, el_name, out_pkg, out_json, train_loss):
    pkg_dir = OUT / out_pkg
    nlp2.to_disk(str(pkg_dir))
    pipe2 = nlp2.get_pipe(el_name)

    entry = {
        "spacy_version": spacy.__version__,
        "pipeline": list(nlp2.pipe_names),
        "el_name": el_name,
        "train_loss": train_loss,
        "cfg": {
            "labels_discard": list(pipe2.labels_discard),
            "n_sents": int(pipe2.n_sents),
            "incl_prior": bool(pipe2.incl_prior),
            "incl_context": bool(pipe2.incl_context),
            "entity_vector_length": int(pipe2.kb.entity_vector_length),
            "overwrite": bool(pipe2.cfg["overwrite"]),
            "candidates_batch_size": int(pipe2.candidates_batch_size),
            "threshold": None if pipe2.threshold is None else float(pipe2.threshold),
        },
        "kb": kb_entry(pipe2.kb),
        "kb_contents_sha256": sha256(pkg_dir / el_name / "kb" / "contents"),
        "docs": [],
    }

    blank_tokens = nlp2.make_doc
    for text in PROBE:
        # component-wise replay: senter -> entity_ruler -> entity_linker,
        # recording the EL predict intermediates on the fully-annotated doc
        doc = blank_tokens(text)
        for name, proc in nlp2.pipeline:
            if name == el_name:
                ents_out, sents_out = predict_detail(proc, doc)
                kb_ids = [e["kb_id"] for e in ents_out]
                proc.set_annotations([doc], kb_ids)
            else:
                doc = proc(doc)
        doc_entry = {
            "text": text,
            "n_tokens": len(doc),
            "sents": sents_out,
            "ents": [
                {
                    "start": e["start"],
                    "end": e["end"],
                    "label": e["label"],
                    "text": e["text"],
                    "kb_id": e["kb_id"],
                    "path": e["path"],
                    "window": e.get("window"),
                    "prior_probs": e["prior_probs"],
                    "sims": e["sims"],
                    "scores": e["scores"],
                    "sentence_encoding": e["sentence_encoding"],
                    "sentence_norm": e.get("sentence_norm"),
                    "candidates": e["candidates"],
                }
                for e in ents_out
            ],
            "token_ent_kb_id": [t.ent_kb_id_ for t in doc],
        }
        entry["docs"].append(doc_entry)

    with open(OUT / out_json, "w") as f:
        json.dump(entry, f, indent=1)

    # KB round-trip dir (from_disk -> to_disk of the PACKAGE KB): the
    # from_disk reader allocates nr_entities+1 vector rows, so this
    # roundtripped contents file is one zero row LONGER than the shipped one.
    kb2 = InMemoryLookupKB(nlp2.vocab, entity_vector_length=1)
    kb2.from_disk(str(pkg_dir / el_name / "kb"))
    rt_dir = OUT / (out_pkg + "_kb_roundtrip")
    kb2.to_disk(str(rt_dir))
    return entry


losses = {}
for (pkg, json_name, el_name, el_config) in [
    ("el_pkg", "el_expected.json", "entity_linker", {}),
    (
        "el_np_pkg",
        "el_np_expected.json",
        "entity_linker_np",
        {"incl_prior": False, "n_sents": 1},
    ),
    (
        "el_thresh_pkg",
        "el_thresh_expected.json",
        "entity_linker_pt",
        {"incl_context": False, "threshold": 0.55},
    ),
]:
    nlp = build_pipeline(el_config, el_name=el_name)
    # the shared KB file each package trains from (and ships a copy of)
    kb_file_dir = OUT / "kb_source"
    build_kb(nlp.vocab).to_disk(str(kb_file_dir))
    loss = train(nlp, kb_file_dir, el_name)
    entry = dump(nlp, el_name, pkg, json_name, loss)
    chosen = [
        (d["text"], e["text"], e["kb_id"], e["path"])
        for d in entry["docs"]
        for e in d["ents"]
    ]
    print(f"{pkg}: loss={loss:.4f}")
    for c in chosen:
        print("   ", c)

# raw KB dir built purely via add_entity/add_alias (vectors table has exactly
# nr_entities rows) for the byte-parity test
nlp0 = spacy.blank("en")
build_kb(nlp0.vocab).to_disk(str(OUT / "kb_direct"))
print("kb_direct + kb_source + roundtrips written")
print("done")
