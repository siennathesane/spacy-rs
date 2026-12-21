import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.pipeline._parser_internals.nonproj import deprojectivize
nlp = spacy.load("en_core_web_sm")
parser = nlp.get_pipe("parser")

def raw_parse(text):
    doc = nlp.make_doc(text)
    for name, proc in nlp.pipeline:
        if name == "parser":
            break
        doc = proc(doc)
    states = parser.predict([doc])
    parser.moves.set_annotations(states[0], doc)
    return doc

for text in [
    "The city that the conference is held in is famous for its food.",
    "The street that the hotel is located on is closed for repairs today.",
    "She found the job that she had been looking for since last year.",
]:
    doc = raw_parse(text)
    raw_heads = [t.head.i for t in doc]
    raw_deps = [t.dep_ for t in doc]
    deprojectivize(doc)
    moved = [(i, h, nh, d) for i, (h, nh, d) in enumerate(zip(raw_heads, [t.head.i for t in doc], raw_deps)) if h != nh]
    print(text[:45], "| moved:", moved)
