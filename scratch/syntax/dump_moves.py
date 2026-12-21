"""Dump the moves tables (parser / NER) and tagger labels from en_core_web_sm."""
import json

import srsly
import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.load("en_core_web_sm")
parser = nlp.get_pipe("parser")
ner = nlp.get_pipe("ner")
tagger = nlp.get_pipe("tagger")

strings = parser.vocab.strings


def dump_moves(moves):
    classes = []
    for i in range(moves.n_moves):
        name = moves.get_class_name(i)
        if "-" in name:
            move, label_str = name.split("-", 1)
        else:
            move, label_str = name, ""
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
        "labels": {str(k): dict(v) for k, v in moves.labels.items()},
    }


res = {
    "parser_root_label": strings[parser.moves.root_label],
    "parser_root_label_hash": parser.moves.root_label,
    "parser_moves": dump_moves(parser.moves),
    "ner_moves": dump_moves(ner.moves),
    "tagger_labels": list(tagger.labels),
    "tag_label_hashes": [strings[t] for t in tagger.labels],
}
srsly.write_json("/Users/sienna/Development/spacy-rs/scratch/syntax/moves_info.json", res)
print("parser n_moves:", res["parser_moves"]["n_moves"])
print("parser classes:", [c["name"] for c in res["parser_moves"]["classes"]])
print("ner n_moves:", res["ner_moves"]["n_moves"])
print("ner classes:", [c["name"] for c in res["ner_moves"]["classes"]])
print("tagger labels:", res["tagger_labels"])
print("parser labels dict:", json.dumps(res["parser_moves"]["labels"], indent=0)[:1200])
print("ner labels dict:", json.dumps(res["ner_moves"]["labels"], indent=0)[:1200])
