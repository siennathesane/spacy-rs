//! End-to-end en_core_web_md pipeline test, gated on SPACY_MD_MODEL_DIR
//! (gitignored model dir; skips cleanly otherwise). This is the md
//! done-criterion in test form: real vectors table loaded into the vocab
//! (20000 x 300, 684830 keys), StaticVectors nodes in the shared tok2vec /
//! ner graphs hydrated with it (ORTH appended as the extra last feature
//! column), rule-mode lemmatizer + attribute ruler over the NN output, and
//! greedy parser/ner (md carries no beam cfg keys -> width 1 defaults).
//!
//! Expected token annotations are the Python ground truth (spaCy 3.8.21
//! vendored build, en_core_web_md-3.8.0), regenerated with:
//!   OMP_NUM_THREADS=1 .venv/bin/python -I scratch/pipeline/parity.py \
//!       <md-dir> "<text>" > crates/spacy-pipeline/tests/fixtures/md_parity_apple.json

use spacy_pipeline::Language;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

const APPLE_TEXT: &str = "Apple is looking at buying U.K. startup for $1 billion. Steve Jobs said: \
\"I'm very excited about this deal!\" The deal, which was signed on Jan. 27, 2024, will close by \
March in San Francisco. Dr. Smith and Ms. Johnson don't believe it'll cost $3.50 more; they're \
wrong, aren't they?";

#[test]
fn md_end_to_end_when_model_dir_set() {
    let Ok(model_dir) = std::env::var("SPACY_MD_MODEL_DIR") else {
        eprintln!("skipping: set SPACY_MD_MODEL_DIR to the en_core_web_md-3.8.0 package dir");
        return;
    };
    let nlp = Language::load_model_dir(&model_dir).expect("md loads end-to-end");

    // vectors wiring: the real table is on the vocab (Python: vocab.vectors)
    assert_eq!(nlp.vocab.vectors_length(), 300, "md vectors_length");
    let vectors = nlp.vocab.vectors.as_ref().expect("md vectors table");
    assert_eq!(vectors.n_rows(), 20000);
    assert_eq!(vectors.n_keys(), 684830);

    // static vectors wiring: the shared tok2vec (and the ner embed) carry
    // include_static_vectors embeddings, hydrated at load time
    let tok2vec = nlp.upstreams.get("tok2vec").expect("md tok2vec upstream");
    assert!(tok2vec.has_static_vectors(), "md tok2vec has StaticVectors");
    let ner = nlp.pipeline.iter().find_map(|c| match c {
        spacy_pipeline::Component::Ner(n) => Some(n),
        _ => None,
    });
    let ner = ner.expect("md ner component");
    let ner_tok2vec = ner
        .model
        .as_ref()
        .and_then(|m| m.tok2vec.as_deref())
        .expect("md ner embedded tok2vec");
    assert!(ner_tok2vec.has_static_vectors(), "md ner has StaticVectors");

    // pipeline shape: senter constructed but disabled (Python semantics —
    // disabled pipes load and stay constructed; they only skip the run
    // loop, and nlp.pipe_names reports the active set)
    assert_eq!(
        nlp.pipeline_names,
        [
            "tok2vec",
            "tagger",
            "parser",
            "senter",
            "attribute_ruler",
            "lemmatizer",
            "ner"
        ]
    );
    assert_eq!(nlp.disabled, ["senter"]);
    assert_eq!(
        nlp.pipe_names(),
        ["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner"]
    );
    // beam defaults: md cfg carries no beam keys -> width 1 (greedy path)
    let beam = nlp.beam_cfgs.get("parser").copied().unwrap_or_default();
    assert_eq!(beam.width, 1);
    assert_eq!(beam.density, 0.0);

    let doc = nlp.pipe(APPLE_TEXT).expect("md pipe");
    let want = fixture("md_parity_apple.json");
    let want: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(want).unwrap()).unwrap();

    assert_eq!(doc.len(), want["tokens"].as_array().unwrap().len());
    assert_eq!(doc.text(), want["text"].as_str().unwrap());
    for (i, want_tok) in want["tokens"].as_array().unwrap().iter().enumerate() {
        let t = doc.token(i);
        assert_eq!(t.text(), want_tok["text"].as_str().unwrap(), "token {i} text");
        assert_eq!(t.tag_(), want_tok["tag_"].as_str().unwrap(), "token {i} tag_");
        assert_eq!(t.pos_(), want_tok["pos_"].as_str().unwrap(), "token {i} pos_");
        assert_eq!(
            t.lemma_(),
            want_tok["lemma_"].as_str().unwrap(),
            "token {i} lemma_"
        );
        assert_eq!(
            t.morph_(),
            want_tok["morph_"].as_str().unwrap(),
            "token {i} morph_"
        );
        assert_eq!(t.dep_(), want_tok["dep_"].as_str().unwrap(), "token {i} dep_");
        assert_eq!(
            t.head_index(),
            want_tok["head"].as_u64().unwrap() as usize,
            "token {i} head"
        );
        assert_eq!(
            t.is_sent_start(),
            want_tok["is_sent_start"].as_bool(),
            "token {i} is_sent_start"
        );
        assert_eq!(
            t.ent_iob_(),
            want_tok["ent_iob_"].as_str().unwrap(),
            "token {i} ent_iob_"
        );
        assert_eq!(
            t.ent_type_(),
            want_tok["ent_type_"].as_str().unwrap(),
            "token {i} ent_type_"
        );
    }
    // entities as char offsets
    let ents: Vec<(usize, usize, String)> = doc
        .ents()
        .iter()
        .map(|e| {
            let span = doc.span(e.start, e.end);
            (
                span.start_char(),
                span.end_char(),
                doc.vocab.strings.get(e.label).unwrap_or("").to_string(),
            )
        })
        .collect();
    let want_ents: Vec<(usize, usize, String)> = want["ents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["start"].as_u64().unwrap() as usize,
                e["end"].as_u64().unwrap() as usize,
                e["label"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(ents, want_ents, "doc.ents char offsets + labels");
}
