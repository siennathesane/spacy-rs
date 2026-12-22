//! Differential + format tests for the `InMemoryLookupKB` port:
//! - byte parity of the binary `contents` file against Python-written KB
//!   dirs (scratch/el/dump_el_pkg.py, vendored spaCy 3.8.21),
//! - from_disk -> to_disk round-trip byte parity (the Python quirk where
//!   the reloaded vectors table carries an extra EMPTY row that writes zero
//!   bytes),
//! - candidate-generation parity (stored order, priors, freqs, vectors),
//! - add_entity/add_alias validation semantics (E133/E134/E141),
//! - the CandidateSource trait surface over the bundled KB.

use spacy_core::Vocab;
use spacy_el::{CandidateSource, KbCandidateSource, KnowledgeBase};
use std::sync::Arc;

fn fixtures_dir() -> String {
    format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"))
}

/// Build the fixture KB in Rust from the Python KB introspection in
/// el_expected.json, following the RECORDED INSERTION ORDERS (the KB file's
/// entry/alias sections follow insertion order; the JSON maps are keyed).
/// The fixture script draws the entity vectors once at import, so kb_direct,
/// kb_source and every package KB share identical bytes.
fn build_fixture_kb(vocab: &Arc<Vocab>, expected: &serde_json::Value) -> KnowledgeBase {
    let mut kb = KnowledgeBase::new(vocab.clone(), 8);
    // entities in the JSON are f32 values round-tripped through f64 —
    // `as f32` recovers the exact bits (json.dumps of a float(np.float32)
    // prints the shortest repr that round-trips to the same f64, and that
    // f64 is the f32 widened; `as f32` narrows back to identical bits)
    for id in expected["kb"]["entity_insertion_order"].as_array().unwrap() {
        let id = id.as_str().unwrap();
        let entry = &expected["kb"]["entities"][id];
        let vector: Vec<f32> = entry["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        kb.add_entity(id, entry["freq"].as_f64().unwrap() as f32, &vector)
            .unwrap();
    }
    for alias in expected["kb"]["alias_insertion_order"].as_array().unwrap() {
        let alias = alias.as_str().unwrap();
        let cands = expected["kb"]["aliases"][alias].as_array().unwrap();
        let entities: Vec<&str> = cands.iter().map(|c| c["entity_"].as_str().unwrap()).collect();
        let probs: Vec<f32> = cands
            .iter()
            .map(|c| c["prior_prob"].as_f64().unwrap() as f32)
            .collect();
        kb.add_alias(alias, &entities, &probs).unwrap();
    }
    kb
}

#[test]
fn rust_built_kb_bytes_match_python_built() {
    // kb_direct/ was written by Python's InMemoryLookupKB.to_disk of a KB
    // built purely via add_entity/add_alias
    let dir = fixtures_dir();
    let python_contents =
        std::fs::read(format!("{dir}/kb_direct/contents")).unwrap();
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!(
            "{dir}/../../../spacy-pipeline/tests/fixtures/el_expected.json"
        ))
        .unwrap(),
    )
    .unwrap();

    let vocab = Vocab::new();
    let kb = build_fixture_kb(&vocab, &expected);
    let rust_contents = kb.write_contents();
    assert_eq!(
        rust_contents.len(),
        python_contents.len(),
        "size mismatch: rust {} vs python {}",
        rust_contents.len(),
        python_contents.len()
    );
    assert_eq!(
        rust_contents, python_contents,
        "Rust-built KB contents differ from the Python-built KB bytes"
    );
}

#[test]
fn loads_python_kb_dir_and_roundtrips_bytes() {
    // kb_pkg/ is the shipped entity_linker/kb of the el_pkg fixture package
    // (add_entity-built: vectors table has exactly nr_entities rows);
    // kb_roundtrip/ is Python's from_disk -> to_disk of that same dir (the
    // reloaded table has an extra EMPTY row that writes zero bytes, so the
    // round-trip must be byte-identical to the original).
    let dir = fixtures_dir();
    let shipped = std::fs::read(format!("{dir}/kb_pkg/contents")).unwrap();
    let roundtrip = std::fs::read(format!("{dir}/kb_roundtrip/contents")).unwrap();
    assert_eq!(shipped, roundtrip, "Python round-trip is not byte-stable");

    let vocab = Vocab::new();
    let mut kb = KnowledgeBase::new(vocab.clone(), 1);
    kb.from_disk(format!("{dir}/kb_pkg")).unwrap();

    // header / table state after read_contents
    assert_eq!(kb.entity_vector_length, 8);
    assert_eq!(kb.get_size_entities(), 10);
    assert_eq!(kb.get_size_aliases(), 10);

    // Rust from_disk -> to_disk must reproduce the same bytes (incl. the
    // empty extra vector row)
    let redumped = kb.write_contents();
    assert_eq!(
        redumped, shipped,
        "Rust from_disk -> write_contents differs from Python's file"
    );

    // to_disk produces the same dir contents (contents byte-equal; the
    // strings.json JSON arrays compare equal after parsing)
    let out = std::env::temp_dir().join("spacy_el_roundtrip_test");
    kb.to_disk(&out).unwrap();
    let out_contents = std::fs::read(out.join("contents")).unwrap();
    assert_eq!(out_contents, shipped);
    let rust_strings: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(out.join("strings.json")).unwrap())
            .unwrap();
    let python_strings: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/kb_pkg/strings.json")).unwrap())
            .unwrap();
    assert_eq!(rust_strings, python_strings);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn candidate_generation_matches_python_knowledge_base() {
    // per-alias candidates in STORED order with exact priors/freqs/vectors,
    // from the Python KB introspection recorded in the expected JSONs
    let dir = fixtures_dir();
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!(
            "{}/../../../spacy-pipeline/tests/fixtures/el_expected.json",
            dir
        ))
        .unwrap(),
    )
    .unwrap();
    let vocab = Vocab::new();
    let source = KbCandidateSource::from_disk(vocab, format!("{dir}/kb_pkg")).unwrap();

    for (alias, cands) in expected["kb"]["aliases"].as_object().unwrap() {
        let got = source.candidates(alias);
        assert_eq!(got.len(), cands.as_array().unwrap().len(), "alias {alias}");
        for (candidate, want) in got.iter().zip(cands.as_array().unwrap()) {
            assert_eq!(candidate.entity_string, want["entity_"].as_str().unwrap());
            assert!(
                (candidate.prior_prob as f64 - want["prior_prob"].as_f64().unwrap()).abs()
                    <= 1e-6,
                "prior mismatch for {alias} -> {}",
                candidate.entity_string
            );
            assert!(
                (candidate.entity_freq as f64 - want["entity_freq"].as_f64().unwrap()).abs()
                    <= 1e-6
            );
            let want_vec: Vec<f64> = want["entity_vector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            for (i, (gv, wv)) in candidate
                .entity_vector
                .iter()
                .map(|v| *v as f64)
                .zip(want_vec)
                .enumerate()
            {
                assert!(
                    (gv - wv).abs() <= 1e-6,
                    "vector[{i}] mismatch for {alias} -> {}",
                    candidate.entity_string
                );
            }
        }
    }

    // ambiguity + ordering: "Amazon" carries two candidates in stored order
    let amazon = source.candidates("Amazon");
    assert_eq!(
        amazon.iter().map(|c| c.entity_string.as_str()).collect::<Vec<_>>(),
        vec!["Qamazon", "Qnile"]
    );
    assert!(amazon[0].prior_prob > amazon[1].prior_prob);

    // unknown alias / entity / pair semantics
    assert!(source.candidates("Zzzzz").is_empty());
    assert!(!source.contains_alias("Zzzzz"));
    assert!(!source.contains_entity("Zzzzz"));
    assert_eq!(source.get_vector("Zzzzz"), vec![0.0; 8]);
    assert_eq!(source.get_vector("Qnile").len(), 8);
    assert_eq!(source.get_prior_prob("Qnile", "Amazon"), 0.3);
    assert_eq!(source.get_prior_prob("Qboeing", "Amazon"), 0.0);
    assert_eq!(source.entity_vector_length(), 8);
    assert_eq!(source.get_size_entities(), 10);
    assert!(!source.is_empty());
    // the KB's entity/alias string sets (Python PreshMap order is
    // hash-table order — compared as sets)
    let mut entities = source.get_entity_strings();
    entities.sort();
    assert_eq!(
        entities,
        vec![
            "Qairbus", "Qamazon", "Qapple", "Qbanana", "Qberlin", "Qboeing", "Qgoogle",
            "Qnile", "Qorange", "Qparis"
        ]
    );
}

#[test]
fn add_entity_add_alias_validation_semantics() {
    let vocab = Vocab::new();
    let mut kb = KnowledgeBase::new(vocab.clone(), 4);
    kb.add_entity("Q1", 0.5, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    // duplicate add is a silent skip (Python warns W018)
    kb.add_entity("Q1", 0.9, &[0.0, 1.0, 0.0, 0.0]).unwrap();
    assert_eq!(kb.get_size_entities(), 1);
    assert_eq!(kb.get_vector("Q1"), vec![1.0, 0.0, 0.0, 0.0]);
    // E141: wrong vector length
    assert!(kb.add_entity("Q2", 0.5, &[1.0]).is_err());
    // E134: unknown entity in add_alias
    assert!(kb.add_alias("a", &["Qmissing"], &[0.5]).is_err());
    // E133: prob sum > 1.00001
    assert!(kb.add_alias("a", &["Q1", "Q1"], &[0.6, 0.6]).is_err());
    // E890: empty alias
    assert!(kb.add_alias("", &["Q1"], &[0.5]).is_err());
    // duplicate alias is a silent skip (W017)
    kb.add_alias("dup", &["Q1"], &[0.5]).unwrap();
    kb.add_alias("dup", &["Q1"], &[0.9]).unwrap();
    assert_eq!(kb.get_size_aliases(), 1);
    assert_eq!(kb.get_prior_prob("Q1", "dup"), 0.5);
    // unknown (entity, alias) pair -> 0.0
    assert_eq!(kb.get_prior_prob("Q1", "nope"), 0.0);
    // empty KB state (E139 shape)
    assert!(!kb.is_empty());
    assert!(KnowledgeBase::new(vocab, 4).is_empty());
}

/// An external store mock — the shape a future OpenSearch-backed crate
/// implements to slot into the pipeline behind the same trait boundary.
struct MockRemoteSource {
    vector_length: usize,
}

impl CandidateSource for MockRemoteSource {
    fn entity_vector_length(&self) -> usize {
        self.vector_length
    }

    fn candidates(&self, alias: &str) -> Vec<spacy_el::Candidate> {
        if alias != "remote" {
            return Vec::new();
        }
        vec![spacy_el::Candidate {
            entity_hash: 42,
            entity_string: "Qremote".to_string(),
            entity_freq: 0.1,
            entity_vector: vec![0.5; self.vector_length],
            alias_hash: 7,
            alias_string: alias.to_string(),
            prior_prob: 0.9,
        }]
    }

    fn get_vector(&self, _entity: &str) -> Vec<f32> {
        vec![0.0; self.vector_length]
    }

    fn get_prior_prob(&self, _entity: &str, _alias: &str) -> f32 {
        0.0
    }

    fn contains_entity(&self, entity: &str) -> bool {
        entity == "Qremote"
    }

    fn contains_alias(&self, alias: &str) -> bool {
        alias == "remote"
    }

    fn get_size_entities(&self) -> usize {
        1
    }

    fn get_size_aliases(&self) -> usize {
        1
    }

    fn get_entity_strings(&self) -> Vec<String> {
        vec!["Qremote".to_string()]
    }

    fn get_alias_strings(&self) -> Vec<String> {
        vec!["remote".to_string()]
    }
}

#[test]
fn external_candidate_source_impls_the_contract() {
    // the trait is object-safe and implementable outside the KB container
    // (Send + Sync so the component can hold Arc<dyn CandidateSource>)
    let source: Arc<dyn CandidateSource> = Arc::new(MockRemoteSource { vector_length: 3 });
    let cands = source.candidates("remote");
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].entity_string, "Qremote");
    assert_eq!(cands[0].entity_vector.len(), 3);
    assert!(source.candidates("other").is_empty());
    assert!(!source.is_empty());
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MockRemoteSource>();
}
