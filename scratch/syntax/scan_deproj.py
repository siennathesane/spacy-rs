"""Find sentences whose raw sm parse (pipeline-identical) emits || decorations."""
import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)

nlp = spacy.load("en_core_web_sm")
parser = nlp.get_pipe("parser")

CANDIDATES = [
    "Before you install spaCy and its dependencies, make sure that your `pip` install is up to date.",
    "The evidence that she gathered before the trial seemed convincing to everyone.",
    "This is the paper that I told you about yesterday.",
    "What did you put the book on in the morning?",
    "She is easy to talk to about important issues.",
    "The committee which approved the measure met yesterday afternoon.",
    "He put the book on the shelf in the corner of the room.",
    "The candidate that I voted for won the election last week.",
    "That depends on what you are interested in learning this year.",
    "The doctors gave the patient the medicine which he needed badly.",
    "Which channel did you tell her to watch the show on last night?",
    "It is important to have friends you can rely on in difficult times.",
    "The manager that the report was sent to approved the budget quickly.",
    "We talked about the plan which the board approved last Tuesday morning.",
    "She found the job that she had been looking for since last year.",
    "The city that the conference is held in is famous for its food.",
    "I gave the money to the man who was standing near the door outside.",
    "The song that they played at the party was written by my friend.",
    "This is the kind of thing that journalists are accused of doing these days.",
    "The street that the hotel is located on is closed for repairs today.",
]

for text in CANDIDATES:
    doc = nlp.make_doc(text)
    for name, proc in nlp.pipeline:
        if name == "parser":
            break
        doc = proc(doc)
    states = parser.predict([doc])
    parser.moves.set_annotations(states[0], doc)
    raw = [t.dep_ for t in doc]
    if any("||" in d for d in raw):
        print("FOUND:", text)
        print("  raw:", raw)
        from spacy.pipeline._parser_internals.nonproj import deprojectivize
        deprojectivize(doc)
        print("  deproj:", [t.dep_ for t in doc])
        print("  heads:", [t.head.i for t in doc])
