//! Differential test: tagger argmax + tag-map application, against the real
//! en_core_web_sm pipeline output (tagger -> attribute ruler), spaCy
//! v3.8.21. Fixture: tests/fixtures/tag_map.json.
//!
//! The Rust side receives the scores as a one-hot matrix at the tags the
//! real pipeline predicted, so `Tagger::tag_with_scores` must reproduce the
//! exact tag / POS / morph hashes the pipeline wrote.

mod common;

use common::{doc_from, load_json};
use serde::Deserialize;
use spacy_core::{TagMap, UNSET};
use spacy_syntax::Tagger;
use std::collections::HashMap;

#[derive(Deserialize)]
struct TaggerFixture {
    labels: Vec<String>,
    label_hashes: Vec<u64>,
    tag_map: HashMap<String, TagMapEntry>,
    tagged_docs: Vec<TaggedDoc>,
}

#[derive(Deserialize)]
struct TagMapEntry {
    tag_hash: u64,
    #[allow(dead_code)]
    pos: String,
    pos_hash: u64,
    morph: String,
    morph_hash: u64,
}

#[derive(Deserialize)]
struct TaggedDoc {
    words: Vec<String>,
    spaces: Vec<bool>,
    tags: Vec<String>,
    tag_hashes: Vec<u64>,
    pos_hashes: Vec<u64>,
    morph_hashes: Vec<u64>,
    #[allow(dead_code)]
    morph_strs: Vec<String>,
}

fn build_tagger(fx: &TaggerFixture) -> Tagger {
    let mut entries = HashMap::new();
    for e in fx.tag_map.values() {
        entries.insert(e.tag_hash, (e.pos_hash, e.morph_hash));
    }
    Tagger::with_label_hashes(
        fx.labels.clone(),
        fx.label_hashes.clone(),
        TagMap { entries },
        false,
    )
}

#[test]
fn tag_map_covers_all_tags() {
    let fx: TaggerFixture = load_json("tag_map.json");
    // Every fine tag the tagger can emit has a tag-map entry (the sm model's
    // attribute ruler was built from tag_map.json).
    for (tag, hash) in fx.labels.iter().zip(&fx.label_hashes) {
        let entry = fx
            .tag_map
            .get(tag)
            .unwrap_or_else(|| panic!("tag {tag:?} missing from tag map"));
        assert_eq!(entry.tag_hash, *hash, "tag {tag:?} hash");
    }
    // Canonical empty-morph convention: "_" hashes to the reserved symbol id.
    let sp_entry = fx.tag_map.get("_SP").expect("_SP entry");
    assert_eq!(sp_entry.morph, "_");
    assert_eq!(sp_entry.morph_hash, 456);
}

#[test]
fn argmax_plus_tag_map_matches_pipeline_output() {
    let fx: TaggerFixture = load_json("tag_map.json");
    let tagger = build_tagger(&fx);

    for (di, doc_fx) in fx.tagged_docs.iter().enumerate() {
        let n = doc_fx.words.len();
        // One-hot scores at the pipeline-predicted tags.
        let mut scores = ndarray::Array2::<f32>::zeros((n, fx.labels.len()));
        for (i, tag) in doc_fx.tags.iter().enumerate() {
            let col = fx
                .labels
                .iter()
                .position(|l| l == tag)
                .unwrap_or_else(|| panic!("tag {tag:?} not in label list"));
            scores[[i, col]] = 1.0;
        }
        let words: Vec<&str> = doc_fx.words.iter().map(|s| s.as_str()).collect();
        let mut doc = doc_from(&words, &doc_fx.spaces);
        tagger.tag_with_scores(&mut doc, &scores).unwrap();

        assert_eq!(
            doc.tags, doc_fx.tag_hashes,
            "doc {di}: tag hashes (argmax -> label id -> tag hash)"
        );
        assert_eq!(
            doc.pos, doc_fx.pos_hashes,
            "doc {di}: POS hashes (tag_map application)"
        );
        assert_eq!(
            doc.morphs, doc_fx.morph_hashes,
            "doc {di}: morph hashes (canonicalized by Morphology.add)"
        );
    }
}

#[test]
fn preset_tags_are_preserved_without_overwrite() {
    let fx: TaggerFixture = load_json("tag_map.json");
    let tagger = build_tagger(&fx);
    let doc_fx = &fx.tagged_docs[0];
    let n = doc_fx.words.len();
    let words: Vec<&str> = doc_fx.words.iter().map(|s| s.as_str()).collect();
    let mut doc = doc_from(&words, &doc_fx.spaces);
    // Preset tags on the first two tokens; scores would predict something
    // else there.
    doc.tags[0] = 987654321;
    doc.tags[1] = 123456789;
    let mut scores = ndarray::Array2::<f32>::zeros((n, fx.labels.len()));
    for (i, tag) in doc_fx.tags.iter().enumerate() {
        let col = fx.labels.iter().position(|l| l == tag).unwrap();
        scores[[i, col]] = 1.0;
    }
    tagger.tag_with_scores(&mut doc, &scores).unwrap();
    // overwrite=false: preset tags kept...
    assert_eq!(doc.tags[0], 987654321);
    assert_eq!(doc.tags[1], 123456789);
    // ...and the attribute-ruler still runs over the FINAL tags: preset tags
    // have no tag-map entry, so POS/morph stay unset.
    assert_eq!(doc.pos[0], UNSET);
    assert_eq!(doc.morphs[0], UNSET);
    // The rest of the tokens are tagged + mapped normally.
    assert_eq!(doc.tags[2], doc_fx.tag_hashes[2]);
    assert_eq!(doc.pos[2], doc_fx.pos_hashes[2]);
}
