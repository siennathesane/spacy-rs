import spacy
assert spacy.__version__ == "3.8.21", (
    f"ground-truth spaCy must be the vendored 3.8.21 build, got {spacy.__version__}"
)
from spacy.tokens import Doc
nlp = spacy.load("en_core_web_sm")
vocab = nlp.vocab
moves = nlp.get_pipe("parser").moves
doc = Doc(vocab, words=["a","b","c","d"], spaces=[True,True,True,False])
st = moves.init_batch([doc])[0]
names = [moves.get_class_name(i) for i in range(moves.n_moves)]
for name in ["S","S","S","D","D","D","S","S","R-dep","D","D","D"]:
    ok = moves.is_valid(st, name)
    print(name, "valid:", ok, "stack:", st.stack, "queue:", st.queue, "b_i:", st._b_i, "heads:", [st.H(i) for i in range(4)])
    if not ok:
        break
    moves.transition(st, name)
print("final:", st.is_final(), "stack:", st.stack, "queue:", st.queue, "b_i:", st._b_i)
