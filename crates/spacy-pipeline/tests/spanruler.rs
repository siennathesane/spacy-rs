//! Differential replay tests for the SpanRuler port against Python-built
//! packages (`scratch/textcat_spanruler_senter/dump_spanruler_pkg.py`,
//! spaCy 3.8.21):
//! - default config (spans_key "ruler", overwrite, no ents),
//! - token + phrase patterns, pattern `id`s (repr-tuple matcher keys),
//! - same-span different-label dedup (set-of-Span semantics) and sort order,
//! - spans_filter = first_longest_spans_filter,
//! - annotate_ents with the default ents_filter (filter_chain_spans) over
//!   an entity_ruler pipeline (keep + overwrite),
//! - ents_filter = prioritize_existing_ents_filter,
//! - two rulers merging one spans key (overwrite=False group merge).

use spacy_pipeline::{Language, Pipe};

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

fn replay_case(pkg: &str, expected_file: &str) {
    let dir = fixtures_dir();
    let lang =
        Language::load_model_dir(format!("{dir}/{pkg}")).expect("package load");
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/{expected_file}")).unwrap(),
    )
    .unwrap();

    assert_eq!(
        lang.pipeline_names,
        expected["pipeline"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap().to_string())
            .collect::<Vec<_>>(),
        "pipeline for {pkg}"
    );

    for doc_entry in expected["docs"].as_array().unwrap() {
        let text = doc_entry["text"].as_str().unwrap();
        let doc = lang.pipe(text).expect("pipe");
        assert_eq!(
            doc.len(),
            doc_entry["n_tokens"].as_u64().unwrap() as usize,
            "tokenization mismatch for {text:?}"
        );

        // doc.spans groups
        for (key, expected_spans) in doc_entry["spans"].as_object().unwrap() {
            let group = doc.span_group(key);
            match expected_spans {
                serde_json::Value::Null => {
                    assert!(
                        group.is_none(),
                        "unexpected spans group {key} for {text:?}"
                    );
                }
                spans_json => {
                    let group = group.unwrap_or_else(|| {
                        panic!("missing spans group {key} for {text:?}")
                    });
                    let expected_list = spans_json.as_array().unwrap();
                    assert_eq!(
                        group.spans.len(),
                        expected_list.len(),
                        "span count for key {key} text {text:?} ({pkg}): {:?} vs {:?}",
                        group
                            .spans
                            .iter()
                            .map(|s| (s.start, s.end, s.label, s.id))
                            .collect::<Vec<_>>(),
                        expected_list,
                    );
                    for (got, exp) in group.spans.iter().zip(expected_list) {
                        assert_eq!(got.start, exp["start"].as_u64().unwrap() as usize, "span start {text:?} {key}");
                        assert_eq!(got.end, exp["end"].as_u64().unwrap() as usize, "span end {text:?} {key}");
                        let got_label = doc
                            .vocab
                            .strings
                            .get(got.label)
                            .unwrap_or("")
                            .to_string();
                        assert_eq!(
                            got_label,
                            exp["label"].as_str().unwrap(),
                            "span label for {text:?} {key}"
                        );
                        let got_id = doc.vocab.strings.get(got.id).unwrap_or("").to_string();
                        assert_eq!(
                            got_id,
                            exp["id"].as_str().unwrap(),
                            "span id for {text:?} {key}"
                        );
                        assert_eq!(
                            got.start_char, exp["start_char"].as_u64().unwrap() as usize,
                            "span start_char for {text:?} {key}"
                        );
                        assert_eq!(
                            got.end_char, exp["end_char"].as_u64().unwrap() as usize,
                            "span end_char for {text:?} {key}"
                        );
                    }
                }
            }
        }

        // doc.ents
        let expected_ents = doc_entry["ents"].as_array().unwrap();
        let ents = doc.ents();
        assert_eq!(
            ents.len(),
            expected_ents.len(),
            "ents count for {text:?} ({pkg}): {:?}",
            ents.iter()
                .map(|e| (e.start, e.end))
                .collect::<Vec<_>>()
        );
        for (got, exp) in ents.iter().zip(expected_ents) {
            let span = doc.span(got.start, got.end);
            assert_eq!(got.start, exp["start"].as_u64().unwrap() as usize);
            assert_eq!(got.end, exp["end"].as_u64().unwrap() as usize);
            assert_eq!(
                doc.vocab.strings.get(got.label).unwrap_or(""),
                exp["label"].as_str().unwrap()
            );
            assert_eq!(span.start_char(), exp["start_char"].as_u64().unwrap() as usize);
            assert_eq!(span.end_char(), exp["end_char"].as_u64().unwrap() as usize);
        }
    }
}

#[test]
fn spanruler_default_patterns() {
    replay_case("spanruler_default_pkg", "spanruler_default_expected.json");
}

#[test]
fn spanruler_annotate_ents_keep() {
    replay_case("spanruler_ents_pkg", "spanruler_ents_expected.json");
}

#[test]
fn spanruler_annotate_ents_overwrite() {
    replay_case(
        "spanruler_ents_overwrite_pkg",
        "spanruler_ents_overwrite_expected.json",
    );
}

#[test]
fn spanruler_ents_prioritize_filter() {
    replay_case(
        "spanruler_ents_prioritize_pkg",
        "spanruler_ents_prioritize_expected.json",
    );
}

#[test]
fn spanruler_spans_filter_first_longest() {
    replay_case(
        "spanruler_filtered_pkg",
        "spanruler_filtered_expected.json",
    );
}

#[test]
fn spanruler_two_rulers_merge_key() {
    replay_case("spanruler_merge_pkg", "spanruler_merge_expected.json");
}
