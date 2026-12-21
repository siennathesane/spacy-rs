"""Generate differential-test fixtures from real spaCy v3.8.21 transition systems.

Drives ArcEager / BiluoPushDown with forced (oracle or scripted) move sequences
on small token sequences, dumping per-step state fingerprints + valid-move sets
and final Doc arrays. Also dumps parser/NER model step scores (ParserStepModel)
and the tagger tag map.

Outputs into crates/spacy-syntax/tests/fixtures/.
"""
import json
import math
import os

import srsly
import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.tokens import Doc, Span
from spacy.training import Example

OUT = "/Users/sienna/Development/spacy-rs/crates/spacy-syntax/tests/fixtures"

nlp = spacy.load("en_core_web_sm")
vocab = nlp.vocab
strings = vocab.strings

parser_pipe = nlp.get_pipe("parser")
ner_pipe = nlp.get_pipe("ner")
tagger_pipe = nlp.get_pipe("tagger")
attr_ruler = nlp.get_pipe("attribute_ruler")


def mk_doc(words, spaces, sent_starts=None):
    return Doc(vocab, words=words, spaces=spaces, sent_starts=sent_starts)


def set_gold_parse(doc, heads, deps):
    for i, (h, dep) in enumerate(zip(heads, deps)):
        doc[i].head = doc[h]
        doc[i].dep_ = dep


def snap_state(moves, state, n):
    arcs = sorted((int(a["head"]), int(a["child"]), int(a["label"])) for a in state.arcs)
    return {
        "stack": [int(x) for x in state.stack],  # S(0) first (top)
        "queue": [int(x) for x in state.queue],
        "b_i": int(state._b_i),
        "heads": [int(state.H(i)) for i in range(n)],
        "arcs": [[h, c, l] for (h, c, l) in arcs],
        "ent_open": bool(state.entity_is_open()),
        "ent_start": int(state.E(0)),
    }


def valid_set(moves, state):
    names = [moves.get_class_name(i) for i in range(moves.n_moves)]
    return [i for i in range(moves.n_moves) if moves.is_valid(state, names[i])]


def dump_moves_system(moves):
    classes = []
    for i in range(moves.n_moves):
        name = moves.get_class_name(i)
        move, _, label_str = name.partition("-") if "-" in name else (name, "", "")
        if "-" not in name:
            label_str = ""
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


# ---------------------------------------------------------------------------
# Parser (arc-eager) traces
# ---------------------------------------------------------------------------

PARSER_CASES = [
    {
        "name": "svo_prep",
        "words": ["The", "cat", "sat", "on", "the", "mat", "."],
        "spaces": [True, True, True, True, True, False, False],
        "heads": [2, 2, 2, 2, 5, 3, 2],
        "deps": ["det", "nsubj", "ROOT", "prep", "det", "pobj", "punct"],
    },
    {
        "name": "right_branch_chain",
        "words": ["She", "saw", "a", "book", "with", "a", "cover"],
        "spaces": [True] * 6 + [False],
        "heads": [1, 1, 3, 1, 3, 6, 4],
        "deps": ["nsubj", "ROOT", "det", "dobj", "prep", "det", "pobj"],
    },
    {
        "name": "left_embedding",
        "words": ["That", "the", "dog", "ran", "surprised", "everyone"],
        "spaces": [True] * 5 + [False],
        "heads": [4, 2, 3, 4, 4, 4],
        "deps": ["mark", "det", "nsubj", "csubj", "ROOT", "dobj"],
    },
    {
        "name": "possessive",
        "words": ["Mary", "'s", "mother", "wrote", "books"],
        "spaces": [False, True, True, True, False],
        "heads": [2, 2, 3, 3, 3],
        "deps": ["poss", "poss", "nsubj", "ROOT", "dobj"],
    },
    {
        "name": "two_sentences",
        "words": ["Hi", "there", "!", "Dogs", "run", "fast", "."],
        "spaces": [True, True, True, True, True, False, False],
        "heads": [0, 0, 0, 4, 4, 4, 4],
        "deps": ["intj", "attr", "punct", "nsubj", "ROOT", "advmod", "punct"],
        "sent_starts": [True, None, None, True, None, None, None],
    },
    {
        "name": "unshift_forced",
        # Scripted sequence (not oracle): exercises unshift/reshiftable paths.
        "words": ["a", "b", "c", "d"],
        "spaces": [True, True, True, False],
        "scripted": ["S", "S", "S", "D", "D", "D", "S", "L-dep", "S", "R-dep", "D", "D"],
    },
    {
        "name": "preset_sent_starts",
        "words": ["One", "two", "three", "four"],
        "spaces": [True, True, True, False],
        "heads": [1, 1, 3, 3],
        "deps": ["dep", "ROOT", "dep", "ROOT"],
        "sent_starts": [True, False, True, False],
    },
]


def gen_parser_case(moves, case):
    n = len(case["words"])
    doc = mk_doc(case["words"], case["spaces"], case.get("sent_starts"))
    state = moves.init_batch([doc])[0]
    if "scripted" in case:
        names = [moves.get_class_name(i) for i in range(moves.n_moves)]
        seq = [names.index(name) for name in case["scripted"]]
    else:
        ref = mk_doc(case["words"], case["spaces"], case.get("sent_starts"))
        set_gold_parse(ref, case["heads"], case["deps"])
        example = Example(doc, ref)
        gold = moves.init_gold(state, example)
        seq = moves.get_oracle_sequence_from_state(state.copy(), gold)

    steps = []
    replay_state = moves.init_batch([doc])[0]
    for step_i, clas in enumerate(seq):
        name = moves.get_class_name(clas)
        valid = valid_set(moves, replay_state)
        snap = snap_state(moves, replay_state, n)
        steps.append(
            {
                "step": step_i,
                "clas": int(clas),
                "name": name,
                "valid": valid,
                "before": snap,
            }
        )
        moves.apply_transition(replay_state, name)
    assert replay_state.is_final(), (
        f"case {case['name']}: replay did not reach final state "
        f"(oracle len={len(seq)})"
    )
    final_snap = snap_state(moves, replay_state, n)

    out_doc = mk_doc(case["words"], case["spaces"], case.get("sent_starts"))
    moves.set_annotations(replay_state, out_doc)
    final = {
        "heads": [int(t.head.i) for t in out_doc],
        "dep_hashes": [int(t.dep) for t in out_doc],
        "dep_strs": [t.dep_ for t in out_doc],
        "sent_starts": [
            None if t.is_sent_start is None else bool(t.is_sent_start) for t in out_doc
        ],
        "state": final_snap,
    }
    return {
        "name": case["name"],
        "words": case["words"],
        "spaces": case["spaces"],
        "sent_presets": case.get("sent_starts"),
        "n_tokens": n,
        "steps": steps,
        "final": final,
    }


# ---------------------------------------------------------------------------
# NER traces
# ---------------------------------------------------------------------------

NER_CASES = [
    {
        "name": "ent_middle",
        "words": ["Apple", "hired", "John", "Smith", "."],
        "spaces": [True, True, True, True, False],
        "ents": [(2, 4, "PERSON")],
    },
    {
        "name": "ent_start",
        "words": ["Apple", "hired", "someone", "today"],
        "spaces": [True, True, True, False],
        "ents": [(0, 1, "ORG")],
    },
    {
        "name": "ent_end",
        "words": ["They", "moved", "to", "Big", "Apple", "City"],
        "spaces": [True, True, True, True, True, False],
        "ents": [(3, 6, "GPE")],
    },
    {
        "name": "adjacent_ents",
        "words": ["John", "Smith", "visited", "New", "York"],
        "spaces": [True, True, True, True, False],
        "ents": [(0, 2, "PERSON"), (3, 5, "GPE")],
    },
    {
        "name": "long_ent",
        "words": ["The", "Bank", "of", "New", "York", "Mellon", "opened"],
        "spaces": [True] * 6 + [False],
        "ents": [(1, 6, "ORG")],
    },
    {
        "name": "no_ents",
        "words": ["Nothing", "special", "here"],
        "spaces": [True, True, False],
        "ents": [],
    },
]


def gen_ner_case(moves, case):
    n = len(case["words"])
    doc = mk_doc(case["words"], case["spaces"])
    ref = mk_doc(case["words"], case["spaces"])
    for start, end, label in case["ents"]:
        ref.ents = list(ref.ents) + [Span(ref, start, end, label=label)]
    example = Example(doc, ref)

    state = moves.init_batch([doc])[0]
    gold = moves.init_gold(state, example)
    seq = moves.get_oracle_sequence_from_state(state.copy(), gold)

    steps = []
    replay_state = moves.init_batch([doc])[0]
    for step_i, clas in enumerate(seq):
        name = moves.get_class_name(clas)
        valid = valid_set(moves, replay_state)
        snap = snap_state(moves, replay_state, n)
        steps.append(
            {
                "step": step_i,
                "clas": int(clas),
                "name": name,
                "valid": valid,
                "before": snap,
            }
        )
        moves.apply_transition(replay_state, name)
    assert replay_state.is_final(), (
        f"case {case['name']}: NER replay did not reach final state "
        f"(oracle len={len(seq)})"
    )
    final_snap = snap_state(moves, replay_state, n)

    out_doc = mk_doc(case["words"], case["spaces"])
    moves.set_annotations(replay_state, out_doc)
    final = {
        "ents": [
            [int(e.start), int(e.end), e.label_, int(e.label)] for e in out_doc.ents
        ],
        "ent_iob": [int(t.ent_iob) for t in out_doc],
        "ent_type_hashes": [int(t.ent_type) for t in out_doc],
        "state": final_snap,
    }
    return {
        "name": case["name"],
        "words": case["words"],
        "spaces": case["spaces"],
        "gold_ents": [[s, e, l] for (s, e, l) in case["ents"]],
        "n_tokens": n,
        "steps": steps,
        "final": final,
    }


# ---------------------------------------------------------------------------
# ParserStepModel score rounds (parser + NER)
# ---------------------------------------------------------------------------


def gen_step_model_fixture(pipe, docs, sys_dump):
    step_model = pipe.model.predict(docs)
    moves = pipe.moves
    state2vec = step_model.state2vec

    import numpy as np

    lower = pipe.model.get_ref("lower")
    W = lower.get_param("W")  # (nF, nO, nP, nI)
    pad = lower.get_param("pad")  # (1, nF, nO, nP)
    lower_b = lower.get_param("b")  # (nO, nP)

    # Recompute the precompute table exactly as PrecomputableAffine.forward does,
    # as a verification copy (Rust computes it from W/pad/b itself).
    tokvecs_arr = np.asarray(step_model.tokvecs, dtype="f")
    W_flat = W.reshape((-1, W.shape[3]))
    n_tok = tokvecs_arr.shape[0]
    cached = np.zeros((n_tok + 1, W_flat.shape[0]), dtype="f")
    cached[1:] = tokvecs_arr @ W_flat.T
    cached[0] = pad.reshape((-1,))
    cached = cached.reshape((n_tok + 1, W.shape[0], W.shape[1] * W.shape[2]))

    statics = {
        "nF": int(state2vec.nF),
        "nO": int(state2vec.nO),
        "nP": int(state2vec.nP),
        "has_upper": pipe.model.attrs["has_upper"],
        "lower_w": W.tolist(),  # (nF, nO, nP, nI)
        "lower_pad": pad.reshape((pad.shape[1], -1)).tolist(),  # (nF, nO*nP)
        "lower_b": np.asarray(lower_b).tolist(),  # (nO, nP)
        "cached_check": cached.tolist(),  # (n_tokens+1, nF, nO*nP)
        "tokvecs": tokvecs_arr.tolist(),  # (n_tokens, nI)
        "class_mask": step_model._class_mask.tolist(),
    }
    if statics["has_upper"]:
        upper = pipe.model.get_ref("upper")
        statics["upper_w"] = upper.get_param("W").tolist()  # (n_classes, hidden)
        statics["upper_b"] = upper.get_param("b").tolist()
        statics["n_classes"] = int(upper.get_dim("nO"))
    else:
        statics["upper_w"] = None
        statics["upper_b"] = None
        statics["n_classes"] = int(state2vec.get_dim("nO"))

    states = moves.init_batch(docs)
    rounds = []
    guard = 0
    while any(not s.is_final() for s in states):
        guard += 1
        assert guard < 200, "too many rounds"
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
            if best == -1:
                raise RuntimeError("no valid move; cannot force-final from python")
            moves.apply_transition(s, names[best])
        rounds.append(
            {
                "n_states": len(unfinished),
                "ids": ids.tolist(),
                "scores": scores.tolist(),
                "guesses": guesses,
            }
        )

    finals = []
    for doc, state in zip(docs, states):
        moves.set_annotations(state, doc)
        finals.append(
            {
                "heads": [int(t.head.i) for t in doc],
                "dep_hashes": [int(t.dep) for t in doc],
                "dep_strs": [t.dep_ for t in doc],
                "ents": [
                    [int(e.start), int(e.end), e.label_] for e in doc.ents
                ],
            }
        )
    return {
        "system": sys_dump,
        "docs": [
            {"words": [t.text for t in d], "spaces": [bool(t.whitespace_) for t in d]}
            for d in docs
        ],
        "statics": statics,
        "rounds": rounds,
        "finals": finals,
    }


# ---------------------------------------------------------------------------
# Tagger fixture
# ---------------------------------------------------------------------------


def gen_tagger_fixture():
    tag_map = {}
    for entry in attr_ruler.patterns:
        pats, attrs = entry["patterns"], entry["attrs"]
        if (
            len(pats) == 1
            and len(pats[0]) == 1
            and len(pats[0][0]) == 1
            and "TAG" in pats[0][0]
            and isinstance(pats[0][0]["TAG"], str)
        ):
            tag = pats[0][0]["TAG"]
            pos_str = attrs.get("POS", "")
            morph_str = attrs.get("MORPH", "_")
            tag_map[tag] = {
                "tag_hash": strings.add(tag),
                "pos": pos_str,
                "pos_hash": strings.add(pos_str) if pos_str else 0,
                "morph": morph_str,
                "morph_hash": strings.add(morph_str),
            }
    labels = list(tagger_pipe.labels)
    docs = [
        nlp.make_doc("The cat sat on the mat."),
        nlp.make_doc("Apple hired John Smith in London."),
        nlp.make_doc("I was running quickly."),
    ]
    for d in docs:
        for _, proc in nlp.pipeline:
            if proc is tagger_pipe:
                break
            d = proc(d)
        tagger_pipe(d)
        for _, proc in nlp.pipeline:
            if proc is tagger_pipe:
                continue
            if proc is ner_pipe:
                break
            d = proc(d)
    # Expected POS/morph for the tagger seam = pure tag_map application on
    # the final tags (the pipeline additionally applies word-specific
    # attribute-ruler rules, dumped separately as pipeline_* for reference).
    tagged = []
    for d in docs:
        pos_via_map = []
        morph_via_map = []
        for t in d:
            entry = tag_map.get(t.tag_)
            pos_via_map.append(entry["pos_hash"] if entry else 0)
            morph_via_map.append(entry["morph_hash"] if entry else 0)
        tagged.append(
            {
                "words": [t.text for t in d],
                "spaces": [bool(t.whitespace_) for t in d],
                "tags": [t.tag_ for t in d],
                "tag_hashes": [int(t.tag) for t in d],
                "pos_hashes": pos_via_map,
                "morph_hashes": morph_via_map,
                "pipeline_pos_hashes": [int(t.pos) for t in d],
                "pipeline_morph_hashes": [int(t.morph.key) for t in d],
                "morph_strs": [str(t.morph) for t in d],
            }
        )
    return {
        "labels": labels,
        "label_hashes": [strings[t] for t in labels],
        "tag_map": tag_map,
        "tagged_docs": tagged,
    }


def main():
    os.makedirs(OUT, exist_ok=True)

    parser_moves = parser_pipe.moves
    ner_moves = ner_pipe.moves

    parser_sys = dump_moves_system(parser_moves)
    ner_sys = dump_moves_system(ner_moves)
    parser_sys["root_label"] = "ROOT"
    parser_sys["root_label_hash"] = parser_moves.root_label

    parser_cases = []
    for c in PARSER_CASES:
        print("parser case:", c["name"], flush=True)
        parser_cases.append(gen_parser_case(parser_moves, c))
    parser_fixture = {
        "system": parser_sys,
        "cases": parser_cases,
    }
    srsly.write_json(os.path.join(OUT, "arc_eager_traces.json"), parser_fixture)

    ner_cases = []
    for c in NER_CASES:
        print("ner case:", c["name"], flush=True)
        ner_cases.append(gen_ner_case(ner_moves, c))
    ner_fixture = {
        "system": ner_sys,
        "cases": ner_cases,
    }
    srsly.write_json(os.path.join(OUT, "ner_traces.json"), ner_fixture)

    # Step-model fixtures: real model weights + greedy rounds.
    parser_docs = [
        mk_doc(["The", "cat", "sat", "on", "the", "mat", "."], [True, True, True, True, True, False, False])
    ]
    srsly.write_json(
        os.path.join(OUT, "parser_step_scores.json"),
        gen_step_model_fixture(parser_pipe, parser_docs, parser_sys),
    )

    ner_docs = [
        mk_doc(["Apple", "hired", "John", "Smith", "in", "London", "."], [True] * 6 + [False])
    ]
    srsly.write_json(
        os.path.join(OUT, "ner_step_scores.json"),
        gen_step_model_fixture(ner_pipe, ner_docs, ner_sys),
    )

    srsly.write_json(os.path.join(OUT, "tag_map.json"), gen_tagger_fixture())

    print("wrote fixtures to", OUT)
    for f in os.listdir(OUT):
        print(" ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")


if __name__ == "__main__":
    main()
