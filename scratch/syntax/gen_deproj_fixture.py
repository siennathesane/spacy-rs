"""Generate the deprojectivize differential fixture.

Two cases:
1. The integration's failing sentence (its raw parse has NO decorations on
   the Python side — a full round-exact parity fixture to isolate where a
   divergent argmax could pick a decorated class).
2. A sentence whose raw parse DOES contain `X||Y` labels (found by scanning)
   and whose heads change under deprojectivize — the deprojection ground
   truth.

For both: dump the exact rounds (feature ids, scores, argmax guesses), the
raw post-set_annotations arrays (before postprocesses hooks), and the
post-deprojectivize arrays (ground truth, cross-checked against the full
nlp pipeline).
"""
import json
import os
import sys

# Pin BLAS threading before numpy imports: multi-threaded sgemm varies at ulp
# level run-to-run, which can flip near-tied argmax (e.g. L-prep vs
# L-prep||acomp) and make the parse itself nondeterministic.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import srsly
import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.pipeline._parser_internals.nonproj import deprojectivize

from gen_fixtures import dump_moves_system

OUT = "/Users/sienna/Development/spacy-rs/crates/spacy-syntax/tests/fixtures"

TEXTS = [
    # The integration's failing sentence. With the real pipeline tokvecs its
    # raw parse has NO decorations (plain `prep`) — the `prep||acomp` the
    # integration saw is a near-tie argmax flip; this case pins a
    # round-exact parity fixture for that exact input.
    "Before you install spaCy and its dependencies, make sure that your "
    "`pip` install is up to date.",
    # Stably-decorated case: the raw parse emits `pobj||prep` and the HEAD
    # scheme lifts the token's head (6 -> 7) while stripping the label.
    "The city that the conference is held in is famous for its food.",
]

nlp = spacy.load("en_core_web_sm")
parser_pipe = nlp.get_pipe("parser")
moves = parser_pipe.moves


def gen_case(text, require_decoration):
    doc = nlp.make_doc(text)
    # The parser's tok2vec is a Tok2VecListener: run the pipeline up to
    # (excluding) the parser, exactly as Language.__call__ does.
    for name, proc in nlp.pipeline:
        if name == "parser":
            break
        doc = proc(doc)
    step_model = parser_pipe.model.predict([doc])
    state2vec = step_model.state2vec

    lower = parser_pipe.model.get_ref("lower")
    W = lower.get_param("W")
    pad = lower.get_param("pad")
    lower_b = lower.get_param("b")
    tokvecs_arr = np.asarray(step_model.tokvecs, dtype="f")

    statics = {
        "nF": int(state2vec.nF),
        "nO": int(state2vec.nO),
        "nP": int(state2vec.nP),
        "has_upper": parser_pipe.model.attrs["has_upper"],
        "lower_w": W.tolist(),
        "lower_pad": pad.reshape((pad.shape[1], -1)).tolist(),
        "lower_b": np.asarray(lower_b).tolist(),
        "tokvecs": tokvecs_arr.tolist(),
        "class_mask": step_model._class_mask.tolist(),
        "upper_w": parser_pipe.model.get_ref("upper").get_param("W").tolist(),
        "upper_b": parser_pipe.model.get_ref("upper").get_param("b").tolist(),
        "n_classes": int(parser_pipe.model.get_ref("upper").get_dim("nO")),
    }

    states = moves.init_batch([doc])
    rounds = []
    guard = 0
    while any(not s.is_final() for s in states):
        guard += 1
        assert guard < 300, "too many rounds"
        unfinished = [s for s in states if not s.is_final()]
        ids = step_model.get_token_ids(unfinished)
        scores, _ = step_model(unfinished, is_train=False)
        names = [moves.get_class_name(i) for i in range(moves.n_moves)]
        guesses = []
        for i, s in enumerate(unfinished):
            valid = [moves.is_valid(s, names[j]) for j in range(moves.n_moves)]
            best = -1
            for j in range(moves.n_moves):
                if valid[j] and (best == -1 or scores[i][j] > scores[i][best]):
                    best = j
            guesses.append(best)
            moves.apply_transition(s, names[best])
        rounds.append(
            {
                "n_states": len(unfinished),
                "ids": ids.tolist(),
                "scores": scores.tolist(),
                "guesses": guesses,
            }
        )
    assert states[0].is_final()

    # Raw: exactly what Parser.set_annotations writes BEFORE postprocesses.
    moves.set_annotations(states[0], doc)
    raw_dep_strs = [t.dep_ for t in doc]
    if require_decoration:
        assert any("||" in d for d in raw_dep_strs), (
            "expected decorated labels; got %r" % (raw_dep_strs,)
        )
    raw = {
        "heads": [int(t.head.i) for t in doc],
        "dep_strs": raw_dep_strs,
        "dep_hashes": [int(t.dep) for t in doc],
    }
    decorated = any("||" in d for d in raw_dep_strs)

    # Ground truth: the DependencyParser postprocesses hook.
    deprojectivize(doc)
    final = {
        "heads": [int(t.head.i) for t in doc],
        "dep_strs": [t.dep_ for t in doc],
        "dep_hashes": [int(t.dep) for t in doc],
        "sent_starts": [
            None if t.is_sent_start is None else bool(t.is_sent_start) for t in doc
        ],
    }
    if decorated:
        assert raw["heads"] != final["heads"], (
            "expected the HEAD-scheme lift to move at least one head"
        )

    # Cross-check against the full nlp pipeline (parser features don't read
    # TAG, so running the upstream pipes first must give the same parse).
    full = nlp(text)
    assert [t.dep_ for t in full] == final["dep_strs"], (
        "parser-only deprojectivized deps differ from the full pipeline:\n"
        "%r\n%r" % (final["dep_strs"], [t.dep_ for t in full])
    )
    assert [t.head.i for t in full] == final["heads"], (
        "parser-only deprojectivized heads differ from the full pipeline"
    )

    return {
        "text": text,
        "words": [t.text for t in nlp.make_doc(text)],
        "spaces": [bool(t.whitespace_) for t in nlp.make_doc(text)],
        "statics": statics,
        "rounds": rounds,
        "raw": raw,
        "final": final,
        "decorated": decorated,
    }


def main():
    cases = [gen_case(t, require_decoration=(i == 1)) for i, t in enumerate(TEXTS)]
    fixture = {
        "system": dump_moves_system(moves),
        "system_root_label_hash": moves.root_label,
        "cases": cases,
    }
    path = os.path.join(OUT, "parser_deproj.json")
    srsly.write_json(path, fixture)
    for c in cases:
        print("==", c["text"][:60], "decorated:", c["decorated"])
        print("  raw deps:  ", c["raw"]["dep_strs"])
        print("  raw heads: ", c["raw"]["heads"])
        print("  final deps:", c["final"]["dep_strs"])
        print("  final heads:", c["final"]["heads"])
        print("  heads changed under deproj:", c["raw"]["heads"] != c["final"]["heads"])
    print("wrote", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
