//! Differential replay test for the Senter port (`crates/spacy-pipeline/
//! src/senter.rs`) against a Python-trained package with the senter
//! ENABLED in the pipeline (`scratch/textcat_spanruler_senter/
//! dump_senter_pkg.py`, spaCy 3.8.21, blank("sv") tokenizer).
//!
//! None of the released v3 core packages ship senter enabled (every * core
//! _sm/md/lg carries `disabled = ["senter"]`; sentence boundaries come from
//! the parser; trf packages have no senter at all) — this fixture package is
//! the enabled-senter pipeline shape, and the real-model parity run is done
//! against an edited copy of sv_core_news_sm in
//! `scratch/textcat_spanruler_senter/verify_senter_realmodel.sh`.
//!
//! SentenceRecognizer semantics exercised:
//! - per-token argmax over the Tagger.v2 model (labels ("I", "S"): tag_id
//!   1 == sentence start),
//! - `set_annotations` writing token.is_sent_start,
//! - doc.sents boundaries as char offsets,
//! - empty doc (predict on a zero-token doc).

use spacy_pipeline::{Component, Language, Pipe};

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

fn senter_component(lang: &Language) -> &spacy_pipeline::senter::Senter {
    for comp in &lang.pipeline {
        if let Component::Senter(s) = comp {
            return s;
        }
    }
    panic!("no Senter component in pipeline");
}

#[test]
fn senter_enabled_pipeline_parity() {
    let dir = fixtures_dir();
    let lang =
        Language::load_model_dir(format!("{dir}/senter_sv_pkg")).expect("package load");
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/senter_sv_expected.json")).unwrap(),
    )
    .unwrap();

    // the fixture package ships senter ENABLED (not in [nlp] disabled)
    assert_eq!(lang.pipeline_names, vec!["senter".to_string()]);
    assert!(lang.disabled.is_empty());
    // the model is an embedded-tok2vec graph (Tagger.v2 default), so the
    // Pipe::process feature-id path applies
    let comp = senter_component(&lang);
    assert!(!comp.is_listener());
    assert_eq!(comp.overwrite, false);

    for doc_entry in expected["docs"].as_array().unwrap() {
        let text = doc_entry["text"].as_str().unwrap();
        let doc = lang.pipe(text).expect("pipe");
        assert_eq!(
            doc.len(),
            doc_entry["n_tokens"].as_u64().unwrap() as usize,
            "tokenization mismatch for {text:?}"
        );

        // per-token is_sent_start (null when unset — senter sets every token)
        let expected_starts = doc_entry["is_sent_start"].as_array().unwrap();
        assert_eq!(doc.len(), expected_starts.len());
        for (i, exp) in expected_starts.iter().enumerate() {
            let got = doc.is_sent_start(i);
            let exp = match exp {
                serde_json::Value::Null => None,
                v => Some(v.as_bool().unwrap()),
            };
            assert_eq!(
                got, exp,
                "is_sent_start mismatch token {i} for {text:?}"
            );
        }

        // sentence boundaries as char offsets
        let expected_sents = doc_entry["sents"].as_array().unwrap();
        let sents = doc.sents().unwrap_or_default();
        assert_eq!(
            sents.len(),
            expected_sents.len(),
            "sent count for {text:?}: {:?}",
            sents
        );
        for ((start, end), exp) in sents.iter().zip(expected_sents) {
            let span = doc.span(*start, *end);
            assert_eq!(
                span.start_char(),
                exp["start"].as_u64().unwrap() as usize,
                "sent start_char for {text:?}"
            );
            assert_eq!(
                span.end_char(),
                exp["end"].as_u64().unwrap() as usize,
                "sent end_char for {text:?}"
            );
        }
    }
}

/// The existing-annotation guard: `if doc.has_annotation(SENT_START) and
/// not overwrite -> leave as-is` (SentenceRecognizer.set_annotations).
/// Setting a manual boundary before the pipe keeps it (and the doc's other
/// boundaries from the model are only written where unset).
#[test]
fn senter_respects_existing_annotation_without_overwrite() {
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/senter_sv_pkg")).unwrap();
    let mut doc = lang.tokenizer.tokenize("Hej. Hej igen!");
    // pre-set a boundary: token 0 is always a start; mark token 2 too
    doc.set_sent_start(2, Some(true));
    let comp = senter_component(&lang);
    comp.process(&mut doc).unwrap();
    // the manual boundary survives (overwrite=false, annotation present)
    assert_eq!(doc.is_sent_start(2), Some(true));
    // unset positions get the model's predictions (token 0 true, 1 false)
    assert_eq!(doc.is_sent_start(0), Some(true));
    assert_eq!(doc.is_sent_start(1), Some(false));
    assert_eq!(doc.is_sent_start(3), Some(false));
}
