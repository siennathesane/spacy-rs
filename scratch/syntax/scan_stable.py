import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
nlp = spacy.load("en_core_web_sm")
parser = nlp.get_pipe("parser")

CANDS = [
    "What did you put the book on in the morning?",
    "She is easy to talk to about important issues.",
    "The city that the conference is held in is famous for its food.",
    "The street that the hotel is located on is closed for repairs today.",
    "She found the job that she had been looking for since last year.",
    "This is the paper that I told you about yesterday.",
    "The committee which approved the measure met yesterday afternoon.",
]

def raw_parse(text):
    doc = nlp.make_doc(text)
    for name, proc in nlp.pipeline:
        if name == "parser":
            break
        doc = proc(doc)
    states = parser.predict([doc])
    parser.moves.set_annotations(states[0], doc)
    return [t.dep_ for t in doc]

for text in CANDS:
    results = set()
    for _ in range(3):
        raw = raw_parse(text)
        results.add(tuple(raw))
    dec = all(any("||" in d for d in r) for r in results)
    print("STABLE-DECORATED" if dec else ("UNSTABLE" if len(results) > 1 else "stable-plain"), "|", text[:50])
    if dec:
        print("   ", list(results)[0])
