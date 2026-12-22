//! Differential replay tests for the spancat / spancat_singlelabel /
//! span_finder ports against Python-trained toy packages
//! (`scratch/spans/dump_spancat_pkg.py`):
//! - candidate generation parity (incl. edge docs: empty, 1-token),
//! - raw score parity within 1e-4 (full model forward incl. mean_max
//!   reducer pooling + extract_spans + logistic/softmax),
//! - exact final doc.spans groups (spans, labels, key, attrs scores),
//! - spacy.util.filter_spans overlap resolution parity.

use spacy_core::AttrValue;
use spacy_pipeline::{Component, Language, Pipe, util};

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

struct SpanCatRefs<'a> {
    spancat: Option<&'a spacy_pipeline::spancat::SpanCategorizer>,
    finder: Option<&'a spacy_pipeline::spancat::SpanFinder>,
}

fn component_refs<'a>(lang: &'a Language) -> SpanCatRefs<'a> {
    let mut refs = SpanCatRefs { spancat: None, finder: None };
    for comp in &lang.pipeline {
        match comp {
            Component::SpanCat(s) => refs.spancat = Some(s),
            Component::SpanFinder(s) => refs.finder = Some(s),
            _ => {}
        }
    }
    refs
}

fn f32_close(a: f32, b: f64, tol: f64) -> bool {
    (a as f64 - b).abs() <= tol
}

/// Shared replay body for the two spancat variants.
fn replay_spancat(pkg: &str, expected_file: &str) {
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/{pkg}")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{expected_file}")).unwrap())
            .unwrap();
    let refs = component_refs(&lang);
    let comp = refs.spancat.expect("no SpanCat component in pipeline");
    let expected_labels: Vec<String> = expected["labels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(comp.labels, expected_labels);
    assert_eq!(comp.spans_key, expected["cfg"]["spans_key"]);

    let n_docs = expected["docs"].as_array().unwrap().len();
    for (i, doc_entry) in expected["docs"].as_array().unwrap().iter().enumerate() {
        let text = doc_entry["text"].as_str().unwrap();
        let mut doc = lang.tokenizer.tokenize(text);
        assert_eq!(
            doc.len(),
            doc_entry["n_tokens"].as_u64().unwrap() as usize,
            "tokenization mismatch for doc {i}"
        );

        // 1. candidate generation parity (the suggester path)
        let candidates = comp.suggester.candidates(&doc);
        let expected_cands: Vec<(usize, usize)> = doc_entry["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c[0].as_u64().unwrap() as usize,
                    c[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        assert_eq!(
            candidates, expected_cands,
            "candidate mismatch for doc {i} ({text:?})"
        );

        // 2. raw scores (predict; non-mutating)
        let doc_ref: &spacy_core::Doc = &doc;
        let (indices, scores) = comp.predict(std::slice::from_ref(&doc_ref)).unwrap();
        let expected_scores = doc_entry["scores"].as_array().unwrap();
        assert_eq!(indices[0].len(), expected_cands.len());
        let ncols = if scores.nrows() == 0 { 0 } else { scores.ncols() };
        assert_eq!(
            scores.len(),
            expected_scores.len(),
            "score count mismatch for doc {i}"
        );
        for (row, srow) in expected_scores.chunks(ncols.max(1)).enumerate() {
            for (col, v) in srow.iter().enumerate() {
                assert!(
                    f32_close(scores[[row, col]], v.as_f64().unwrap(), 1e-4),
                    "score mismatch doc {i} row {row} col {col}: {} vs {}",
                    scores[[row, col]],
                    v
                );
            }
        }

        // 3. set_annotations (process) + group parity
        comp.process(&mut doc).unwrap();
        let group = doc
            .span_group(&comp.spans_key)
            .unwrap_or_else(|| panic!("no {} group for doc {i}", comp.spans_key));
        let expected_group = &expected["groups"][i];
        assert_eq!(group.name, expected_group["name"].as_str().unwrap());
        let expected_spans = expected_group["spans"].as_array().unwrap();
        assert_eq!(
            group.spans.len(),
            expected_spans.len(),
            "span count mismatch doc {i}"
        );
        for (s, es) in group.spans.iter().zip(expected_spans) {
            assert_eq!(s.start as u64, es["start"].as_u64().unwrap(), "doc {i}");
            assert_eq!(s.end as u64, es["end"].as_u64().unwrap(), "doc {i}");
            let label = doc
                .vocab
                .strings
                .get(s.label)
                .unwrap_or("");
            assert_eq!(label, es["label"].as_str().unwrap(), "doc {i} label");
            assert_eq!(s.id, 0, "doc {i} id unset");
            assert_eq!(s.kb_id, 0, "doc {i} kb_id unset");
            assert_eq!(
                s.start_char as u64,
                es["start_char"].as_u64().unwrap(),
                "doc {i} start_char"
            );
            assert_eq!(
                s.end_char as u64,
                es["end_char"].as_u64().unwrap(),
                "doc {i} end_char"
            );
        }
        // attrs["scores"]: value + shape parity (None when unset)
        let expected_attrs = expected_group["attrs_scores"].as_array();
        let got_scores = group
            .attrs
            .iter()
            .find(|(k, _)| k == "scores")
            .map(|(_, v)| v);
        match (expected_attrs, got_scores) {
            (None, None) => {}
            (Some(exp), Some(AttrValue::NumpyArray { shape, data, .. })) => {
                let exp_vals: Vec<f64> = exp.iter().map(|v| v.as_f64().unwrap()).collect();
                assert_eq!(data.len(), exp_vals.len(), "doc {i} scores len");
                for (a, b) in data.iter().zip(&exp_vals) {
                    assert!(f32_close(*a, *b, 1e-4), "doc {i} attr score {a} vs {b}");
                }
                let exp_shape: Vec<usize> = expected_group["attrs_scores_shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect();
                assert_eq!(*shape, exp_shape, "doc {i} attrs scores shape");
            }
            other => panic!("doc {i}: attrs scores mismatch {other:?}"),
        }
    }
    let _ = n_docs;
}

#[test]
fn spancat_multilabel_replay() {
    replay_spancat("spancat_multilabel_pkg", "spancat_multilabel_expected.json");
}

#[test]
fn spancat_singlelabel_replay() {
    replay_spancat("spancat_single_pkg", "spancat_single_expected.json");
}

#[test]
fn span_finder_replay() {
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/span_finder_pkg")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/span_finder_expected.json"))
            .unwrap())
        .unwrap();
    let refs = component_refs(&lang);
    let finder = refs.finder.expect("no SpanFinder component in pipeline");
    assert_eq!(finder.spans_key, expected["cfg"]["spans_key"]);
    for (i, doc_entry) in expected["docs"].as_array().unwrap().iter().enumerate() {
        let text = doc_entry["text"].as_str().unwrap();
        let mut doc = lang.tokenizer.tokenize(text);
        assert_eq!(doc.len(), doc_entry["n_tokens"].as_u64().unwrap() as usize);
        // raw (start, end) scores
        let doc_ref: &spacy_core::Doc = &doc;
        let scores = finder.predict(doc_ref).unwrap();
        let expected_scores = doc_entry["scores"].as_array().unwrap();
        assert_eq!(scores.len(), expected_scores.len(), "doc {i} score count");
        for (row, srow) in expected_scores.chunks(2).enumerate() {
            for (col, v) in srow.iter().enumerate() {
                assert!(
                    f32_close(scores[[row, col]], v.as_f64().unwrap(), 1e-4),
                    "doc {i} score [{row},{col}] {} vs {}",
                    scores[[row, col]],
                    v
                );
            }
        }
        // set_annotations: starts x ends order + length filters
        finder.process(&mut doc).unwrap();
        let group = doc.span_group(&finder.spans_key).expect("no group");
        let expected_group = &expected["groups"][i];
        let expected_spans = expected_group["spans"].as_array().unwrap();
        assert_eq!(
            group.spans.len(),
            expected_spans.len(),
            "doc {i} span count"
        );
        for (s, es) in group.spans.iter().zip(expected_spans) {
            assert_eq!(s.start as u64, es["start"].as_u64().unwrap(), "doc {i}");
            assert_eq!(s.end as u64, es["end"].as_u64().unwrap(), "doc {i}");
            assert_eq!(s.label, 0);
            assert_eq!(s.start_char as u64, es["start_char"].as_u64().unwrap());
            assert_eq!(s.end_char as u64, es["end_char"].as_u64().unwrap());
        }
    }
}

#[test]
fn spancat_empty_doc_creates_empty_group() {
    // edge doc: ngram > doc length everywhere -> zero candidates; the
    // component still creates an EMPTY group under the spans key
    let dir = fixtures_dir();
    let lang = Language::load_model_dir(format!("{dir}/spancat_multilabel_pkg")).unwrap();
    let doc = lang.pipe("").unwrap();
    let group = doc.span_group("sc").expect("empty doc must create the group");
    assert_eq!(group.name, "sc");
    assert_eq!(group.spans.len(), 0);
    // no scores attr on the empty path (Python returns before setting it)
    assert!(group.attrs.is_empty());
}

#[test]
fn filter_spans_parity() {
    let dir = fixtures_dir();
    let core_fixture = format!("{}/../../../spacy-core/tests/fixtures/span_group_cases.json", dir);
    let fx: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(core_fixture).unwrap()).unwrap();
    let case = fx["cases"]
        .as_array()
        .unwrap()
        .into_iter()
        .find(|c| c["kind"] == "filter_spans")
        .unwrap();
    for c in case["cases"].as_array().unwrap() {
        let input: Vec<spacy_core::SpanData> = c["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let start = s[0].as_u64().unwrap() as usize;
                let end = s[1].as_u64().unwrap() as usize;
                spacy_core::SpanData {
                    id: 0,
                    start,
                    end,
                    start_char: 0,
                    end_char: 0,
                    label: 0,
                    kb_id: 0,
                }
            })
            .collect();
        let kept = util::filter_spans(&input);
        let expected: Vec<(usize, usize)> = c["kept"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize))
            .collect();
        let got: Vec<(usize, usize)> = kept.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(got, expected, "filter_spans mismatch for {:?}", c["input"]);
    }
}
