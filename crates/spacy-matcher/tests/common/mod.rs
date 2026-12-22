//! Shared fixture loading + Doc reconstruction for the differential tests.
//! Docs are rebuilt from the dumped words/spaces/norms (no tokenizer
//! dependency): norms go through `set_norm_override` so NORM matches read the
//! exact Python values; annotations are applied array-wise exactly like the
//! Python doc state (null → unset).

#![allow(dead_code)]

use serde::Deserialize;
use serde_json::Value;
use spacy_core::{Doc, Vocab};
use spacy_matcher::{MatchKey, TokenPattern};
use std::path::Path;
use std::sync::Arc;

pub const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

pub fn load_json(name: &str) -> Value {
    let path = Path::new(FIXTURE_DIR).join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

#[derive(Deserialize, Clone)]
pub struct DocSpec {
    pub name: String,
    #[allow(dead_code)]
    pub text: String,
    pub words: Vec<String>,
    pub spaces: Vec<bool>,
    pub norms: Vec<String>,
    pub tags: Option<Vec<Option<String>>>,
    pub pos: Option<Vec<Option<String>>>,
    pub lemmas: Option<Vec<Option<String>>>,
    pub morphs: Option<Vec<Option<String>>>,
    pub deps: Option<Vec<Option<String>>>,
    pub ents: Vec<(usize, usize, String)>,
    pub stop_lowers: Vec<String>,
}

/// A vocab with the English default stop words (Python derives `is_stop` from
/// the language defaults, identical for blank and sm vocabs).
pub fn vocab() -> Arc<Vocab> {
    let mut v = Vocab::default();
    v.stop_words = spacy_core::EN_STOP_WORDS.iter().map(|s| s.to_string()).collect();
    Arc::new(v)
}

/// The doc-corpus vocab pair: Python's fixture docs live on TWO vocabs (the
/// blank `nlp.vocab` for blank docs, the sm model vocab for annotated docs),
/// and the matchers are all built on the blank one. The stateful
/// `morphology.tags` accumulation from pattern compilation therefore happens
/// on the blank vocab only — replaying cases in fixture order reproduces it.
pub fn corpus_vocabs() -> (Arc<Vocab>, Arc<Vocab>) {
    (vocab(), vocab())
}

pub fn build_doc(vocab: &Arc<Vocab>, spec: &DocSpec) -> Doc {
    let words: Vec<&str> = spec.words.iter().map(|s| s.as_str()).collect();
    let mut doc = Doc::from_words_spaces(vocab, &words, &spec.spaces);
    for (i, norm) in spec.norms.iter().enumerate() {
        doc.set_norm_override(i, vocab.strings.add(norm));
    }
    let mut set_strs = |slot: &mut Vec<spacy_matcher::HashT>, vals: &Option<Vec<Option<String>>>| {
        if let Some(vals) = vals {
            for (i, v) in vals.iter().enumerate() {
                if let Some(v) = v {
                    if !v.is_empty() {
                        slot[i] = vocab.strings.add(v);
                    }
                }
            }
        }
    };
    set_strs(&mut doc.tags, &spec.tags);
    set_strs(&mut doc.pos, &spec.pos);
    set_strs(&mut doc.lemmas, &spec.lemmas);
    set_strs(&mut doc.deps, &spec.deps);
    if let Some(morphs) = &spec.morphs {
        for (i, m) in morphs.iter().enumerate() {
            if let Some(m) = m {
                doc.morphs[i] = doc.vocab.morphology.add(&doc.vocab.strings, m);
            }
        }
    }
    if !spec.ents.is_empty() {
        let ents: Vec<(usize, usize, spacy_matcher::HashT)> = spec
            .ents
            .iter()
            .map(|&(s, e, ref l)| (s, e, vocab.strings.add(l)))
            .collect();
        doc.set_ents(&ents);
    }
    doc
}

pub fn json_match_key(v: &Value) -> MatchKey {
    match v {
        Value::String(s) => MatchKey::Str(s.clone()),
        Value::Number(n) => MatchKey::Int(n.as_i64().expect("key int")),
        other => panic!("bad match key: {other}"),
    }
}

pub fn parse_patterns(v: &Value) -> Vec<TokenPattern> {
    v.as_array()
        .expect("patterns list")
        .iter()
        .map(|p| TokenPattern::from_json(p).expect("parse pattern"))
        .collect()
}

pub fn parse_patterns_lenient(v: &Value) -> spacy_matcher::Result<Vec<TokenPattern>> {
    v.as_array()
        .expect("patterns list")
        .iter()
        .map(TokenPattern::from_json)
        .collect()
}
