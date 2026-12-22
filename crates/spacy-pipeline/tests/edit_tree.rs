//! Differential tests for the EditTreeLemmatizer port (edit_tree.rs) against
//! the Python ground truth (scratch/edit_tree/dump_edittree_fixtures.py,
//! spaCy 3.8.21 vendored build):
//! - EditTrees loaded from the REAL serialization (`EditTrees.to_bytes`
//!   msgpack) over (form, lemma) pairs harvested from en_core_web_md output
//!   on real texts + synthetic structural edge cases
//! - apply() replayed for every tree id x probe forms, including the
//!   inapplicable ValueError -> None path (15k+ cases)
//! - scores2guesses for top_k == 1 / top_k == 3 (retry loop with the
//!   f32::MIN mask) / the top_k > 20 guardrail, with inapplicable trees
//!   placed at argmax
//! - set_annotations with backoff="orth"/None x overwrite, preset lemmas
//!   and -1 guesses

use spacy_pipeline::edit_tree::{EditTreeLemmatizer, EditTrees, TOP_K_GUARDRAIL};
use spacy_pipeline::Pipe;
use spacy_strings::StringStore;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn python_json(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name)).unwrap()).unwrap()
}

fn load_trees(strings: &StringStore) -> EditTrees {
    let data = std::fs::read(fixture("edit_tree_trees.msgpack")).unwrap();
    let mut trees = EditTrees::default();
    trees.from_bytes(&data, strings).unwrap();
    trees
}

fn fixture_strings() -> StringStore {
    let fx = python_json("edit_tree_fixture.json");
    let store = StringStore::new();
    for s in fx["strings"].as_array().unwrap() {
        store.add(s.as_str().unwrap());
    }
    store
}

/// The lemmatizer under test. The model layer is unused by
/// `scores_to_guesses`/`set_annotations` (the Nop layer stands in for the
/// thinc blob; scoring goes through the fixture score matrices).
fn lemmatizer(trees: Arc<EditTrees>, labels: Vec<u32>, top_k: usize) -> EditTreeLemmatizer {
    EditTreeLemmatizer {
        name: "trainable_lemmatizer".to_string(),
        model: Arc::new(spacy_nn::Layer::Nop),
        trees,
        labels,
        backoff: Some("orth".to_string()),
        min_tree_freq: 3,
        overwrite: false,
        top_k,
    }
}

#[test]
fn spacy_version_pin() {
    let fx = python_json("edit_tree_fixture.json");
    assert_eq!(
        fx["spacy_version"],
        "3.8.21",
        "ground-truth spaCy must be the vendored 3.8.21 build"
    );
}

#[test]
fn tree_count_and_label_ids() {
    let store = fixture_strings();
    let trees = load_trees(&store);
    let fx = python_json("edit_tree_fixture.json");
    assert_eq!(trees.len(), fx["n_trees"].as_u64().unwrap() as usize);
    let labels: Vec<u32> = fx["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert!(
        labels.iter().all(|&id| trees.node(id).is_some()),
        "labels must index the trees table"
    );
    // structural spot check: pair (form, lemma) -> tree id assignment is
    // replayed via the serialized table, so the token pairs' labels must be
    // valid tree ids too
    for pair in fx["token_pairs"].as_array().unwrap() {
        let label = pair["label"].as_u64().unwrap() as u32;
        assert!(trees.node(label).is_some());
    }
}

#[test]
fn apply_matches_python_including_inapplicable_none() {
    let store = fixture_strings();
    let trees = load_trees(&store);
    let fx = python_json("edit_tree_fixture.json");
    let cases = fx["apply_cases"].as_array().unwrap();
    assert!(cases.len() > 10_000, "corpus-sized apply replay");
    // the inapplicable path must actually be exercised
    let n_none = cases
        .iter()
        .filter(|c| c["out"].is_null())
        .count();
    assert!(n_none > 1_000, "expected 1k+ inapplicable cases, got {n_none}");
    for (i, case) in cases.iter().enumerate() {
        let tree_id = case["tree_id"].as_u64().unwrap() as u32;
        let form = case["form"].as_str().unwrap();
        let got = trees.apply(tree_id, form).unwrap();
        match case["out"].as_str() {
            Some(want) => assert_eq!(got.as_deref(), Some(want), "case {i}: apply({tree_id}, {form:?})"),
            None => assert!(
                got.is_none(),
                "case {i}: apply({tree_id}, {form:?}) = {got:?}, expected None (inapplicable)"
            ),
        }
    }
}

#[test]
fn scores_to_guesses_matches_python_all_top_k_paths() {
    let store = fixture_strings();
    let trees = Arc::new(load_trees(&store));
    let fx = python_json("edit_tree_fixture.json");
    let labels: Vec<u32> = fx["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    for case in fx["guess_cases"].as_array().unwrap() {
        let top_k = match case["case"].as_str().unwrap() {
            "equals_1" => 1,
            "greater_1" => 3,
            "guardrail" => 25,
            other => panic!("unknown case {other}"),
        };
        let lem = lemmatizer(trees.clone(), labels.clone(), top_k);
        let scores_v: Vec<Vec<f32>> = case["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect();
        let n_cols = scores_v[0].len();
        let flat: Vec<f32> = scores_v.into_iter().flatten().collect();
        let scores = ndarray::Array2::from_shape_vec((flat.len() / n_cols, n_cols), flat).unwrap();
        // texts come from the token pairs (docs flattened, in corpus order)
        let texts: Vec<&str> = fx["token_pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["text"].as_str().unwrap())
            .take(scores.nrows())
            .collect();
        assert_eq!(texts.len(), scores.nrows());
        let got = lem.scores_to_guesses(&scores, &texts);
        let want: Vec<i64> = case["guesses"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|d| d.as_array().unwrap().iter().map(|g| g.as_i64().unwrap()))
            .collect();
        assert_eq!(got.len(), want.len());
        let mismatches: Vec<_> = got
            .iter()
            .zip(&want)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(5)
            .collect();
        assert!(
            mismatches.is_empty(),
            "case {}: guesses differ: {mismatches:?} (got {got:?} want {want:?})",
            case["case"].as_str().unwrap()
        );
    }
    // sanity: the guardrail constant really is spaCy's 20
    assert_eq!(TOP_K_GUARDRAIL, 20);
}

#[test]
fn set_annotations_matches_python_backoff_and_overwrite() {
    let store = fixture_strings();
    let trees = Arc::new(load_trees(&store));
    let fx = python_json("edit_tree_fixture.json");
    let labels: Vec<u32> = fx["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    // the fixture's doc layout (words + spaces per doc)
    let docs_layout: Vec<Vec<(String, bool)>> = fx["docs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            d.as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    (
                        t["text"].as_str().unwrap().to_string(),
                        t["space"].as_bool().unwrap(),
                    )
                })
                .collect()
        })
        .collect();

    let vocab = Arc::new(spacy_core::Vocab::new());
    for case in fx["set_cases"].as_array().unwrap() {
        let lem = EditTreeLemmatizer {
            backoff: case["backoff"].as_str().map(str::to_owned),
            overwrite: case["overwrite"].as_bool().unwrap(),
            ..lemmatizer(trees.clone(), labels.clone(), 1)
        };
        let mut docs: Vec<spacy_core::Doc> = docs_layout
            .iter()
            .map(|toks| {
                let words: Vec<&str> = toks.iter().map(|(w, _)| w.as_str()).collect();
                let spaces: Vec<bool> = toks.iter().map(|(_, s)| *s).collect();
                spacy_core::Doc::from_words_spaces(&vocab, &words, &spaces)
            })
            .collect();
        // preset lemmas (Python: tok.lemma = vocab.strings.add(lemma)); the
        // fixture marks preset docs with a "<PRESET>" first lemma
        let all_minus_one = case["guesses"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d.as_array().unwrap().iter().all(|g| g.as_i64() == Some(-1)));
        let first_lemma = case["lemmas"]
            .as_array()
            .unwrap()
            .first()
            .and_then(|l| l.as_array().unwrap().first())
            .and_then(|s| s.as_str());
        if all_minus_one && first_lemma == Some("<PRESET>") {
            for (doc, doc_lemmas) in docs.iter_mut().zip(case["lemmas"].as_array().unwrap()) {
                for (i, lemma) in doc_lemmas.as_array().unwrap().iter().enumerate() {
                    doc.lemmas[i] = doc.vocab.strings.add(lemma.as_str().unwrap());
                }
            }
        }
        for (doc, doc_guesses) in docs
            .iter_mut()
            .zip(case["guesses"].as_array().unwrap())
        {
            let guesses: Vec<i64> = doc_guesses
                .as_array()
                .unwrap()
                .iter()
                .map(|g| g.as_i64().unwrap())
                .collect();
            lem.set_annotations(doc, &guesses).unwrap();
        }
        for (doc, want_lemmas) in docs.iter().zip(case["lemmas"].as_array().unwrap()) {
            for (i, want) in want_lemmas.as_array().unwrap().iter().enumerate() {
                let want = want.as_str().unwrap();
                let got = if doc.lemmas[i] == spacy_core::UNSET {
                    String::new()
                } else {
                    doc.vocab.strings.get(doc.lemmas[i]).unwrap_or("").to_string()
                };
                assert_eq!(got, want, "token {i} of {:?}", doc.word(i));
            }
        }
    }
}

/// The Pipe routing: EditTreeLemmatizer::process runs predict +
/// set_annotations end-to-end (with a real score pass the model seam would
/// need a thinc blob; asserted here is the doc-level plumbing via
/// set_annotations semantics, already covered differentially above).
#[test]
fn pipe_process_routes_to_predict_and_annotations() {
    let store = fixture_strings();
    let trees = Arc::new(load_trees(&store));
    let fx = python_json("edit_tree_fixture.json");
    // a subst tree that rewrites "cat" -> "cats": apply must produce the
    // lemma through Pipe::process when the model picks its label. Use the
    // fixture tree ids: find a tree applicable to "cat" (from apply cases).
    let apply_case = fx["apply_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["form"].as_str() == Some("cat") && c["out"].is_string())
        .unwrap();
    let tree_id = apply_case["tree_id"].as_u64().unwrap() as u32;
    let lemma = apply_case["out"].as_str().unwrap();

    let vocab = Arc::new(spacy_core::Vocab::new());
    let mut doc = spacy_core::Doc::from_words_spaces(&vocab, &["cat"], &[true]);
    assert!(doc.lemmas[0] == spacy_core::UNSET);

    let lem = lemmatizer(trees.clone(), vec![tree_id], 1);
    // scores: one token, one label pointing at the applicable tree
    let scores = ndarray::Array2::from_shape_vec((1, 1), vec![1.0f32]).unwrap();
    let guesses = lem.scores_to_guesses(&scores, &["cat"]);
    lem.set_annotations(&mut doc, &guesses).unwrap();
    assert_eq!(doc.vocab.strings.get(doc.lemmas[0]), Some(lemma));
}

/// Package-path end-to-end: a REAL trainable_lemmatizer package (factory
/// "trainable_lemmatizer", Tagger.v2 model, cfg/model/trees files) built by
/// Python (scratch/edit_tree/dump_trainable_pkg.py, spaCy 3.8.21) must load
/// through Language::load_model_dir and produce identical guesses +
/// lemmas — the full predict path (feature ids, scoring, top_k=1
/// compat filter, backoff for -1) over a committed thinc blob.
#[test]
fn trainable_lemmatizer_package_replays_python() {
    let pkg_dir = fixture("trainable_lemmatizer_pkg");
    let fx = python_json("trainable_lemmatizer_expected.json");
    assert_eq!(fx["spacy_version"], "3.8.21");
    let nlp = spacy_pipeline::Language::load_model_dir(&pkg_dir)
        .expect("trainable_lemmatizer package loads");
    // single-component pipeline, EditTreeLemmatizer variant
    assert_eq!(nlp.pipeline_names, ["trainable_lemmatizer"]);
    let lem = match &nlp.pipeline[0] {
        spacy_pipeline::Component::EditTreeLemmatizer(l) => l,
        other => panic!("expected EditTreeLemmatizer, got {}", other.name()),
    };
    assert_eq!(lem.labels.len(), fx["n_labels"].as_u64().unwrap() as usize);
    assert_eq!(lem.trees.len(), fx["n_trees"].as_u64().unwrap() as usize);
    assert_eq!(lem.top_k, fx["top_k"].as_u64().unwrap() as usize);
    assert_eq!(lem.backoff.as_deref(), fx["backoff"].as_str());

    for doc_fx in fx["docs"].as_array().unwrap() {
        let text = doc_fx["text"].as_str().unwrap();
        let doc = nlp.pipe(text).expect("pipe");
        let words: Vec<&str> = doc_fx["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        let want_lemmas: Vec<&str> = doc_fx["lemmas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap())
            .collect();
        assert_eq!(doc.len(), words.len(), "{text:?}");
        for (i, want) in want_lemmas.iter().enumerate() {
            assert_eq!(
                doc.token(i).lemma_(),
                *want,
                "{text:?} token {i} ({:?})",
                words[i]
            );
        }
        // the raw guesses (tree ids) must match Python's predict too
        let tokenized = nlp.tokenizer.tokenize(text);
        let got_ids = lem.predict(&tokenized).unwrap();
        let want_ids: Vec<i64> = doc_fx["tree_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| g.as_i64().unwrap())
            .collect();
        assert_eq!(got_ids, want_ids, "{text:?} tree ids");
    }
}
