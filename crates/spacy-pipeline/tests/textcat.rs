//! Differential replay tests for the TextCategorizer port against
//! Python-trained toy packages of every serialized architecture
//! (`scratch/textcat_spanruler_senter/dump_textcat_pkg.py`):
//! - exact doc.cats (labels + scores within 1e-4; the expected values are
//!   Python's f32 scores promoted to f64 by float()),
//! - both factories ("textcat" exclusive / "textcat_multilabel"),
//! - BOW.v3 (softmax + logistic + no_output_layer + length round-up),
//!   BOW.v2 (SparseLinear.v1 transposed indexing, ngram_size=2),
//!   TextCatCNN.v2 (reduce_mean + softmax/logistic),
//!   TextCatReduce.v1 (reduce_last|reduce_mean),
//!   TextCatEnsemble.v2 (BOW | parametric attention + reduce_sum),
//!   TextCatParametricAttention.v1 (Gelu key transform).
//!
//! Fixture note: bow2_multilabel_pkg is ~2MB because SparseLinear.v1's
//! length is fixed at 2**18 (nO * 2**18 f32 weights); every other package
//! uses TextCatBOW.v3 length=1000 (rounds to 1024) to stay small.
//!
//! Edge docs: empty + 1-token texts are included wherever Python handles
//! them. Python itself CRASHES on empty docs for ngram_size >= 2 (thinc
//! NumpyOps.ngrams indexes keys[0] of an empty buffer) and on empty docs for
//! reduce_first/last/max (reduce_last raises on zero-length sequences), so
//! bow2 and reduce probes exclude them.

use spacy_pipeline::{Component, Language, Pipe};

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

fn textcat_component(lang: &Language) -> &spacy_pipeline::textcat::TextCategorizer {
    for comp in &lang.pipeline {
        if let Component::TextCat(t) = comp {
            return t;
        }
    }
    panic!("no TextCat component in pipeline");
}

fn replay_case(pkg: &str, expected_file: &str) {
    let dir = fixtures_dir();
    let lang =
        Language::load_model_dir(format!("{dir}/{pkg}")).expect("package load");
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/{expected_file}")).unwrap(),
    )
    .unwrap();

    let comp = textcat_component(&lang);
    // labels: model output-column order
    let expected_labels: Vec<String> = expected["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(comp.labels, expected_labels, "label order for {pkg}");

    for doc_entry in expected["docs"].as_array().unwrap() {
        let text = doc_entry["text"].as_str().unwrap();
        let mut doc = lang.tokenizer.tokenize(text);
        assert_eq!(
            doc.len(),
            doc_entry["n_tokens"].as_u64().unwrap() as usize,
            "tokenization mismatch for {text:?}"
        );

        // the full pipe path (tokenize -> TextCategorizer.process): compare
        // against Python's nlp(text) cats (pipe_cats — the single-doc batch
        // makes the all-empty predict shortcut apply; batch cats are the
        // model-level reference)
        let doc2 = lang.pipe(text).expect("pipe");
        let expected_cats = doc_entry
            .get("pipe_cats")
            .and_then(|p| p.as_object())
            .unwrap_or(doc_entry["cats"].as_object().unwrap());
        // cats key set: exactly the model labels
        assert_eq!(
            doc2.cats.len(),
            expected_cats.len(),
            "cats key count for {text:?}: {:?} vs {:?}",
            doc2.cats,
            expected_cats
        );
        for (label, value) in expected_cats {
            let got = doc2
                .cats
                .get(label)
                .unwrap_or_else(|| panic!("missing cat {label} for {text:?}"));
            let exp = value.as_f64().unwrap();
            assert!(
                (got - exp).abs() <= 1e-4,
                "cat {label} mismatch for {text:?} ({pkg}): {got} vs {exp}",
            );
        }
        // the Pipe::process path writes the same cats as Language::pipe
        comp.process(&mut doc).unwrap();
        for (label, value) in expected_cats {
            let got = doc.cats.get(label).unwrap();
            let exp = value.as_f64().unwrap();
            assert!(
                (got - exp).abs() <= 1e-4,
                "cat {label} mismatch (Pipe::process) for {text:?}: {got} vs {exp}"
            );
        }
    }
}

#[test]
fn textcat_bow3_softmax() {
    replay_case("bow3_softmax_pkg", "bow3_softmax_expected.json");
}

#[test]
fn textcat_bow3_logistic() {
    replay_case("bow3_logistic_pkg", "bow3_logistic_expected.json");
}

#[test]
fn textcat_bow2_multilabel_ngrams2() {
    replay_case("bow2_multilabel_pkg", "bow2_multilabel_expected.json");
}

#[test]
fn textcat_bow3_no_output_layer() {
    replay_case("bow_noout_pkg", "bow_noout_expected.json");
}

#[test]
fn textcat_cnn_exclusive() {
    replay_case("cnn_exclusive_pkg", "cnn_exclusive_expected.json");
}

#[test]
fn textcat_cnn_multilabel() {
    replay_case("cnn_multilabel_pkg", "cnn_multilabel_expected.json");
}

#[test]
fn textcat_ensemble_parametric_attention() {
    replay_case("ensemble_pkg", "ensemble_expected.json");
}

#[test]
fn textcat_reduce_last_mean() {
    replay_case("reduce_pkg", "reduce_expected.json");
}

#[test]
fn textcat_parametric_attention_gelu() {
    replay_case("para_attn_pkg", "para_attn_expected.json");
}

/// Batch predict parity: the batched scores must equal the per-doc cats the
/// Python probe recorded (Language::pipe processes one doc at a time; the
/// component-level predict takes a batch — both must agree with Python).
#[test]
fn textcat_batch_predict_matches_per_doc() {
    let dir = fixtures_dir();
    for (pkg, expected_file) in [
        ("bow3_softmax_pkg", "bow3_softmax_expected.json"),
        ("cnn_exclusive_pkg", "cnn_exclusive_expected.json"),
        ("ensemble_pkg", "ensemble_expected.json"),
        ("para_attn_pkg", "para_attn_expected.json"),
    ] {
        let lang = Language::load_model_dir(format!("{dir}/{pkg}")).unwrap();
        let expected: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}/{expected_file}")).unwrap(),
        )
        .unwrap();
        let comp = textcat_component(&lang);
        let docs: Vec<spacy_core::Doc> = expected["docs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| lang.tokenizer.tokenize(d["text"].as_str().unwrap()))
            .collect();
        let refs: Vec<&spacy_core::Doc> = docs.iter().collect();
        let scores = comp.predict(&refs).unwrap();
        assert_eq!(scores.nrows(), docs.len());
        for (i, doc_entry) in expected["docs"].as_array().unwrap().iter().enumerate() {
            let expected_cats = doc_entry["cats"].as_object().unwrap();
            for (j, label) in comp.labels.iter().enumerate() {
                if let Some(exp) = expected_cats.get(label).and_then(|v| v.as_f64()) {
                    assert!(
                        (scores[[i, j]] as f64 - exp).abs() <= 1e-4,
                        "batch score mismatch {pkg} doc {i} label {label}: {} vs {exp}",
                        scores[[i, j]]
                    );
                }
            }
        }
    }
}

/// Empty-batch shortcut: `if not any(len(doc))` -> zeros((n_docs, n_labels))
/// (TextCategorizer.predict lines 160-165).
#[test]
fn textcat_empty_batch_returns_zero_scores() {
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/bow3_softmax_pkg")).unwrap();
    let comp = textcat_component(&lang);
    let doc = lang.tokenizer.tokenize("");
    let refs: Vec<&spacy_core::Doc> = vec![&doc];
    let scores = comp.predict(&refs).unwrap();
    assert_eq!(scores.nrows(), 1);
    assert_eq!(scores.ncols(), comp.labels.len());
    for v in scores.iter() {
        assert_eq!(*v, 0.0);
    }
    // a single empty doc through pipe writes zeros into doc.cats
    let mut doc = lang.tokenizer.tokenize("");
    comp.process(&mut doc).unwrap();
    for label in &comp.labels {
        assert_eq!(doc.cats[label], 0.0);
    }
}
