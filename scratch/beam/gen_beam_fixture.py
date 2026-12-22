"""Generate beam-decoding differential fixtures from real spaCy v3.8.21.

Replicates `Parser.beam_parse` (transition_parser.pyx) exactly via
`_beam_utils.BeamBatch` for en_core_web_sm with cfg beam_width/beam_density
set, dumping per-round: the unfinished beam states (beam,slot), their feature
token ids, the raw ParserStepModel score rows, and the beam slot structure
before/after each advance; plus final annotations and the winning beam score
(beam.score). For every doc it also asserts the manual beam path produces the
same annotations as the full pipeline run with the same beam cfg.

Outputs (into crates/spacy-syntax/tests/fixtures/):
  parser_beam.json          width=4, density=0.0, 7 parser docs
  parser_beam_density.json  width=4, density=0.5, 4 parser docs (collapse)
  ner_beam.json             width=4, density=0.0, 4 NER docs
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
assert os.environ["OMP_NUM_THREADS"] == "1", "pin OMP_NUM_THREADS=1 before imports"

import json

import numpy as np
import srsly
import spacy

assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
import thinc

assert thinc.__version__ == "10.0.0", (
    f"ground-truth thinc must be the venv-installed 10.0.0 (owns Beam), got {thinc.__version__}"
)
from spacy.pipeline._parser_internals import _beam_utils

OUT = "/Users/sienna/Development/spacy-rs/crates/spacy-syntax/tests/fixtures"

nlp = spacy.load("en_core_web_sm")
parser_pipe = nlp.get_pipe("parser")
ner_pipe = nlp.get_pipe("ner")
strings = nlp.vocab.strings


def dump_system(moves):
    classes = []
    for i in range(moves.n_moves):
        name = moves.get_class_name(i)
        move, _, label_str = name.partition("-") if "-" in name else (name, "", "")
        classes.append(
            {
                "clas": i,
                "name": name,
                "move": move,
                "label_str": label_str,
                "label_hash": strings.add(label_str),
            }
        )
    return {
        "n_moves": moves.n_moves,
        "classes": classes,
        "labels": {str(k): {l: f for l, f in v.items()} for k, v in moves.labels.items()},
    }


def snapshot(batch):
    """Per-beam slot structure: (history, accumulated score, state finality)."""
    out = []
    flat = batch.get_states()
    idx = 0
    for b in range(len(batch)):
        beam = batch[b]
        slots = []
        for i in range(len(beam)):
            st = flat[idx]
            idx += 1
            slots.append(
                {
                    "hist": [int(x) for x in beam.histories[i]],
                    "score": float(beam.scores[i]),
                    "final": bool(st.is_final()),
                }
            )
        out.append({"slots": slots, "done": bool(beam.is_done)})
    assert idx == len(flat)
    return out


def doc_final(doc, beams_di=None, beam=None, kind="parser"):
    final = {
        "heads": [int(t.head.i) for t in doc],
        "dep_hashes": [int(t.dep) for t in doc],
        "dep_strs": [t.dep_ for t in doc],
        "sent_starts": [
            None if t.is_sent_start is None else bool(t.is_sent_start) for t in doc
        ],
        "ents": [
            [int(e.start), int(e.end), e.label_, int(e.label)] for e in doc.ents
        ],
    }
    if beam is not None:
        final["beam_score"] = float(beam.score)
    return final


def gen_beam_doc(pipe, text, width, density, kind):
    """Replicate Parser.beam_parse for a single doc, dumping every round."""
    doc = nlp.make_doc(text)
    # The sm parser tok2vec is a Tok2VecListener fed from the shared upstream
    # "tok2vec" pipe via doc.tensor (Tok2VecListener.forward reads
    # doc.tensor during prediction; an unset tensor silently yields zero
    # vectors). Run the tok2vec pipe first, exactly as the pipeline does.
    nlp.get_pipe("tok2vec")(doc)
    batch = _beam_utils.BeamBatch(
        pipe.moves, pipe.moves.init_batch([doc]), None, width, density=density
    )
    model = pipe.model.predict([doc])
    tokvecs = np.asarray(model.tokvecs, dtype="f")

    rounds = []
    n_f = None
    guard = 0
    while not batch.is_done:
        guard += 1
        assert guard < 200, "too many beam rounds"
        states = batch.get_unfinished_states()
        if not states:
            break
        scores = model.predict(states)
        ids = model.get_token_ids(states)
        n_f = int(ids.shape[1])
        # (beam, slot) of each unfinished state, in score-row order (the flat
        # walk matches get_unfinished_states / _set_scores row consumption).
        flat = batch.get_states()
        rows = []
        k = 0
        for b in range(len(batch)):
            beam = batch[b]
            for i in range(len(beam)):
                if not flat[k].is_final():
                    rows.append([b, i])
                k += 1
        assert len(rows) == len(states)

        rounds.append(
            {
                "rows": rows,
                "ids": ids.tolist(),
                "scores": scores.tolist(),
                "pre": snapshot(batch),
            }
        )
        batch.advance(scores)
        rounds[-1]["post"] = snapshot(batch)

    beams = list(batch)
    assert len(beams) == 1
    beam = beams[0]
    pipe.set_annotations([doc], beams)

    # Sanity: winning slot must hold a final state.
    assert batch.get_states()[0].is_final(), "winning beam state not final"

    words = [t.text for t in doc]
    spaces = [bool(t.whitespace_) for t in doc]
    return {
        "text": text,
        "words": words,
        "spaces": spaces,
        "tokvecs": tokvecs.tolist(),
        "rounds": rounds,
        "final": doc_final(doc, beam=beam, kind=kind),
    }, n_f


def pipeline_final(text, pipe_name, width, density):
    """Full-pipeline ground truth with the beam cfg set on `pipe_name`."""
    pipe = nlp.get_pipe(pipe_name)
    old = (pipe.cfg.get("beam_width"), pipe.cfg.get("beam_density"))
    pipe.cfg["beam_width"] = width
    pipe.cfg["beam_density"] = density
    doc = nlp(text)
    pipe.cfg["beam_width"], pipe.cfg["beam_density"] = old
    return doc_final(doc)


def gen_fixture(pipe, pipe_name, texts, width, density):
    docs = []
    n_fs = set()
    for text in texts:
        entry, n_f = gen_beam_doc(pipe, text, width, density, pipe_name)
        n_fs.add(n_f)
        # The pipe path must agree with the manual BeamBatch replication.
        # (ents only apply to the NER pipe; the full-pipeline doc carries
        # downstream ents the manual parser path never runs.)
        want = pipeline_final(text, pipe_name, width, density)
        compare_keys = (
            ("heads", "dep_hashes", "sent_starts") if pipe_name == "parser" else ("ents",)
        )
        for key in compare_keys:
            assert entry["final"][key] == want[key], (
                f"manual vs pipeline mismatch for {text!r} key={key}:\n"
                f"  manual:   {entry['final'][key]}\n  pipeline: {want[key]}"
            )
        greedy = pipeline_final_greedy(text, pipe_name)
        entry["beam_differs_from_greedy"] = entry["final"]["heads"] != greedy["heads"]
        docs.append(entry)
        print(
            f"  [{pipe_name} w={width} d={density}] {text[:48]!r}"
            f" rounds={len(entry['rounds'])} differs_from_greedy={entry['beam_differs_from_greedy']}",
            flush=True,
        )
    assert len(n_fs) == 1
    system = dump_system(pipe.moves)
    fixture = {
        "kind": pipe_name,
        "system": system,
        "statics_file": (
            "parser_step_scores.json" if pipe_name == "parser" else "ner_step_scores.json"
        ),
        "nF": n_fs.pop(),
        "width": width,
        "density": density,
        "docs": docs,
    }
    return fixture


def pipeline_final_greedy(text, pipe_name):
    """Pipeline ground truth with greedy decoding (beam cfg untouched)."""
    pipe = nlp.get_pipe(pipe_name)
    old = (pipe.cfg.get("beam_width"), pipe.cfg.get("beam_density"))
    pipe.cfg["beam_width"] = 1
    pipe.cfg["beam_density"] = 0.0
    doc = nlp(text)
    pipe.cfg["beam_width"], pipe.cfg["beam_density"] = old
    return doc_final(doc)


BEAM_WIDTH = 4
BEAM_DENSITY = 0.0

PARSER_TEXTS = [
    "I saw the man with the telescope.",
    "The horse raced past the barn fell.",
    "The old man the boat.",
    "The complex houses married and single soldiers and their families.",
    "The company that researchers hired last week went bankrupt, and its investors lost millions.",
    "Apple hired John Smith, who had worked at Google for ten years, as its new chief executive officer in London.",
    "The cat sat on the mat. Dogs run fast in the park!",
]

NER_TEXTS = [
    "Apple hired John Smith in London.",
    "Facebook hired a new vice president of international communications.",
    "The Bank of New York Mellon opened an office in Tokyo last Tuesday.",
    "Susan Adams and Andrew Smith met Larry Page in Mountain View, California.",
]

DENSITY_TEXTS = PARSER_TEXTS[:4]


def main():
    os.makedirs(OUT, exist_ok=True)
    files = [
        ("parser_beam.json", parser_pipe, "parser", PARSER_TEXTS, 4, 0.0),
        ("parser_beam_density.json", parser_pipe, "parser", DENSITY_TEXTS, 4, 0.5),
        ("ner_beam.json", ner_pipe, "ner", NER_TEXTS, 4, 0.0),
    ]
    for name, pipe, pipe_name, texts, width, density in files:
        print(f"generating {name}", flush=True)
        fixture = gen_fixture(pipe, pipe_name, texts, width, density)
        path = os.path.join(OUT, name)
        # Compact JSON (srsly pretty-prints; the score rows would balloon).
        with open(path, "w") as f:
            json.dump(fixture, f, separators=(",", ":"))
        print(f"  wrote {path} ({os.path.getsize(path)} bytes)", flush=True)


if __name__ == "__main__":
    main()
