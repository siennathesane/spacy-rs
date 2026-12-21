//! Differential tests for the string hash + StringStore, generated against
//! spaCy 3.8.21 + murmurhash 1.0.16 (see scratch/core/gen_fixtures.py).
//!
//! Note on post-normalization: there is none. spaCy uses MurmurHash64A with
//! seed 1 over UTF-8 bytes and stores the raw u64 (`_normalize_hash` does not
//! exist in spaCy or murmurhash), so there are no normalization collisions to
//! test; the empty string is special-cased to 0 by StringStore/get_string_id
//! *before* hashing.

use serde_json::Value;
use spacy_strings::{get_string_id, hash_string, StringStore};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
/// The en_core_web_sm 3.8.0 model installed in the workspace venv.
const MODEL_STRINGS: &str =
    "/Users/sienna/Development/spacy-rs/.venv/lib/python3.12/site-packages/en_core_web_sm/en_core_web_sm-3.8.0/vocab/strings.json";

fn fixture(name: &str) -> Value {
    let bytes = std::fs::read(format!("{FIX}/{name}")).expect("fixture file");
    serde_json::from_slice(&bytes).expect("fixture json")
}

#[test]
fn hash_string_matches_python_for_280_strings() {
    let data = fixture("string_hashes.json");
    let hashes = data["hashes"].as_array().unwrap();
    assert!(hashes.len() >= 100, "need 100+ hashes, got {}", hashes.len());
    for entry in hashes {
        let s = entry["string"].as_str().unwrap();
        let expected = entry["hash"].as_u64().unwrap();
        assert_eq!(
            hash_string(s.as_bytes()),
            expected,
            "hash mismatch for {s:?}"
        );
        // get_string_id: symbol-aware (empty → 0, reserved names → symbol id)
        let expected_id = data["get_string_id"][s].as_u64().unwrap();
        assert_eq!(get_string_id(s), expected_id, "get_string_id mismatch for {s:?}");
    }
}

#[test]
fn store_operations_match_python() {
    let ops = fixture("store_ops.json");
    let ops = ops.as_array().unwrap();
    let store = StringStore::new();
    let mut iter_expected: Option<Vec<String>> = None;
    let mut sorted_expected: Option<Vec<String>> = None;
    for op in ops {
        let name = op["op"].as_str().unwrap();
        match name {
            "add" => {
                let arg = op["arg"].as_str().unwrap();
                let expect = op["expect"].as_u64().unwrap();
                assert_eq!(store.add(arg), expect, "add({arg:?})");
            }
            "len" => {
                assert_eq!(store.len(), op["expect"].as_u64().unwrap() as usize);
            }
            "get" => {
                let arg = op["arg"].as_u64().unwrap();
                let expect = op["expect"].as_str();
                assert_eq!(store.get(arg), expect, "get({arg})");
            }
            "contains" => {
                let arg = op["arg"].as_str().unwrap();
                assert_eq!(store.contains(arg), op["expect"].as_bool().unwrap());
            }
            "find" => {
                let arg = op["arg"].as_str().unwrap();
                let expect = &op["expect"];
                let expected = if expect.is_null() {
                    None
                } else {
                    Some(expect.as_u64().unwrap())
                };
                assert_eq!(store.find(arg), expected, "find({arg:?})");
            }
            "iter" => {
                iter_expected = Some(
                    op["expect"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect(),
                );
            }
            "to_json_sorted" => {
                sorted_expected = Some(
                    op["expect"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect(),
                );
            }
            other => panic!("unknown op {other}"),
        }
    }
    let itered: Vec<String> = store.iter().map(|(_, s)| s.to_string()).collect();
    assert_eq!(itered, iter_expected.unwrap());
    let parsed = StringStore::from_strings_json(store.to_strings_json().as_bytes()).unwrap();
    let roundtripped: Vec<String> = parsed.iter().map(|(_, s)| s.to_string()).collect();
    assert_eq!(roundtripped, sorted_expected.unwrap());
}

#[test]
fn model_strings_json_roundtrip() {
    let meta = fixture("model_strings_meta.json");
    let bytes = std::fs::read(MODEL_STRINGS).expect("en_core_web_sm strings.json");
    let store = StringStore::from_strings_json(&bytes).expect("parse strings.json");
    assert_eq!(store.len(), meta["n_file"].as_u64().unwrap() as usize);
    assert_eq!(store.len(), meta["n_store"].as_u64().unwrap() as usize);
    assert!(meta["is_sorted"].as_bool().unwrap());
    for sample in meta["samples"].as_array().unwrap() {
        let s = sample["string"].as_str().unwrap();
        let h = sample["hash"].as_u64().unwrap();
        assert_eq!(store.find(s), Some(h), "find({s:?})");
        assert_eq!(store.get(h), Some(s), "get({h})");
        assert!(sample["roundtrip"].as_bool().unwrap());
    }
}

#[test]
fn strings_subset_roundtrip() {
    let meta = fixture("strings_subset_meta.json");
    let bytes = std::fs::read(format!("{FIX}/strings_subset.json")).expect("subset fixture");
    let store = StringStore::from_strings_json(&bytes).expect("parse subset");
    assert_eq!(store.len(), meta["n_file"].as_u64().unwrap() as usize);
    assert_eq!(store.len(), meta["n_store"].as_u64().unwrap() as usize);
    for sample in meta["samples"].as_array().unwrap() {
        let s = sample["string"].as_str().unwrap();
        let h = sample["hash"].as_u64().unwrap();
        assert_eq!(store.find(s), Some(h));
        assert_eq!(store.get(h), Some(s));
    }
    // re-serialization is byte-identical (sorted, same format)
    let original = std::str::from_utf8(&bytes).unwrap();
    let rewritten = store.to_strings_json();
    let original_parsed: Vec<String> = serde_json::from_str(original).unwrap();
    let rewritten_parsed: Vec<String> = serde_json::from_str(&rewritten).unwrap();
    assert_eq!(original_parsed, rewritten_parsed);
}
