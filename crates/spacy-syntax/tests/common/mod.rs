//! Shared fixture loading for the differential tests.

#![allow(dead_code)]

use serde::Deserialize;
use spacy_core::{Doc, HashT};
use std::path::Path;
use std::sync::Arc;

pub const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

pub fn load_json<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = Path::new(FIXTURE_DIR).join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// Real Doc construction (same path as the tokenizer): interns words through
/// the vocab (exercising the murmurhash port + lexeme derivation).
pub fn doc_from(words: &[&str], spaces: &[bool]) -> Doc {
    let vocab = Vocab::new();
    Doc::from_words_spaces(&vocab, words, spaces)
}

pub type Vocab = spacy_core::Vocab;

/// New vocab for tests that need to intern strings.
pub fn new_vocab() -> Arc<spacy_core::Vocab> {
    spacy_core::Vocab::new()
}

// -- moves-system fixtures --------------------------------------------------

#[derive(Deserialize)]
pub struct SystemDef {
    pub n_moves: usize,
    pub classes: Vec<ClassDef>,
    pub labels: HashMap<String, HashMap<String, i64>>,
    #[serde(default)]
    pub root_label: String,
    #[serde(default)]
    pub root_label_hash: u64,
}

#[derive(Deserialize)]
pub struct ClassDef {
    pub clas: usize,
    pub name: String,
    #[serde(rename = "move")]
    pub move_code: String,
    pub label_str: String,
    pub label_hash: HashT,
}

impl SystemDef {
    /// label string -> hash, from the dumped class rows.
    pub fn interner(&self) -> impl Fn(&str) -> HashT + '_ {
        let map: HashMap<String, HashT> = self
            .classes
            .iter()
            .map(|c| (c.label_str.clone(), c.label_hash))
            .collect();
        move |s: &str| {
            *map.get(s)
                .unwrap_or_else(|| panic!("fixture interner: no hash dumped for label {s:?}"))
        }
    }
}

// -- trace fixtures (parser + NER) ------------------------------------------

#[derive(Deserialize)]
pub struct TraceFixture {
    pub system: SystemDef,
    pub cases: Vec<CaseDef>,
}

#[derive(Deserialize)]
pub struct CaseDef {
    pub name: String,
    pub words: Vec<String>,
    pub spaces: Vec<bool>,
    #[serde(default)]
    pub sent_presets: Option<Vec<Option<bool>>>,
    pub n_tokens: usize,
    pub steps: Vec<StepDef>,
    #[serde(rename = "final")]
    pub final_: FinalDef,
}

#[derive(Deserialize)]
pub struct StepDef {
    pub step: usize,
    pub clas: usize,
    pub name: String,
    pub valid: Vec<usize>,
    pub before: SnapDef,
}

#[derive(Deserialize)]
pub struct SnapDef {
    /// S(0)-first stack.
    pub stack: Vec<i32>,
    /// B(0)-first buffer.
    pub queue: Vec<i32>,
    pub b_i: i64,
    pub heads: Vec<i32>,
    /// [head, child, label] triples, sorted (map iteration order is
    /// unspecified on both sides).
    pub arcs: Vec<[i64; 3]>,
    pub ent_open: bool,
    pub ent_start: i64,
}

#[derive(Deserialize)]
pub struct FinalDef {
    #[serde(default)]
    pub heads: Vec<usize>,
    #[serde(default)]
    pub dep_hashes: Vec<HashT>,
    #[serde(default)]
    pub dep_strs: Vec<String>,
    #[serde(default)]
    pub sent_starts: Vec<Option<bool>>,
    #[serde(default)]
    pub ents: Vec<[serde_json::Value; 4]>,
    #[serde(default)]
    pub ent_iob: Vec<u8>,
    #[serde(default)]
    pub ent_type_hashes: Vec<HashT>,
    pub state: SnapDef,
}

/// Presets for a replay state, mirroring what `StateC(doc.c, n)` sees.
pub fn presets_from_case(
    n: usize,
    sent_presets: &Option<Vec<Option<bool>>>,
) -> spacy_syntax::TokenPresets {
    let mut sent_start = vec![0i8; n];
    match sent_presets {
        None => {
            if n > 0 {
                sent_start[0] = 1;
            }
        }
        Some(v) => {
            for i in 0..n {
                sent_start[i] = match v[i] {
                    Some(true) => 1,
                    Some(false) => -1,
                    None => 0,
                };
            }
        }
    }
    spacy_syntax::TokenPresets {
        sent_start,
        ent_iob: vec![0; n],
        ent_type: vec![0; n],
        is_space: vec![false; n],
    }
}

/// Doc with the case's sentence presets applied (before any parse
/// annotations, so E043 cannot fire).
pub fn case_doc(case: &CaseDef) -> Doc {
    let words: Vec<&str> = case.words.iter().map(|s| s.as_str()).collect();
    let mut doc = doc_from(&words, &case.spaces);
    if let Some(presets) = &case.sent_presets {
        for (i, p) in presets.iter().enumerate() {
            if let Some(v) = p {
                doc.set_sent_start(i, Some(*v));
            }
        }
    }
    doc
}

/// Compare a Rust state snapshot with the fixture snapshot.
pub fn assert_snap(spec: &str, actual: &spacy_syntax::State, expected: &SnapDef) {
    let depth = actual.stack_depth();
    let stack: Vec<i32> = (0..depth).map(|i| actual.s(i)).collect();
    assert_eq!(stack, expected.stack, "{spec}: stack");
    let blen = actual.buffer_length();
    let queue: Vec<i32> = (0..blen).map(|i| actual.b(i)).collect();
    assert_eq!(queue, expected.queue, "{spec}: queue");
    assert_eq!(actual.b_i as i64, expected.b_i, "{spec}: b_i");
    assert_eq!(actual.heads, expected.heads, "{spec}: heads");
    let mut arcs: Vec<[i64; 3]> = actual
        .arcs()
        .iter()
        .map(|a| [a.head as i64, a.child as i64, a.label as i64])
        .collect();
    arcs.sort();
    assert_eq!(arcs, expected.arcs, "{spec}: arcs");
    assert_eq!(
        actual.entity_is_open(),
        expected.ent_open,
        "{spec}: ent_open"
    );
    assert_eq!(actual.e(0) as i64, expected.ent_start, "{spec}: ent_start");
}

use std::collections::HashMap;

// -- step-model fixtures (ParserStepModel dumps) -----------------------------

use ndarray::Array2;
use spacy_syntax::ParserModel;

#[derive(Deserialize)]
pub struct Statics {
    #[serde(rename = "nF")]
    pub n_f: usize,
    #[serde(rename = "nO")]
    pub n_o: usize,
    #[serde(rename = "nP")]
    pub n_p: usize,
    pub has_upper: bool,
    /// (nF, nO, nP, nI)
    pub lower_w: Vec<Vec<Vec<Vec<f32>>>>,
    /// (nF, nO*nP)
    pub lower_pad: Vec<Vec<f32>>,
    /// (nO, nP)
    pub lower_b: Vec<Vec<f32>>,
    /// (n_tokens+1, nF, nO*nP) — numpy recompute of the table, for verifying
    /// our `precompute`.
    #[serde(default)]
    pub cached_check: Vec<Vec<Vec<f32>>>,
    /// (n_tokens, nI)
    pub tokvecs: Vec<Vec<f32>>,
    pub class_mask: Vec<f32>,
    pub upper_w: Option<Vec<Vec<f32>>>,
    pub upper_b: Option<Vec<f32>>,
    pub n_classes: usize,
}

#[derive(Deserialize)]
pub struct Round {
    pub n_states: usize,
    pub ids: Vec<Vec<i32>>,
    pub scores: Vec<Vec<f32>>,
    pub guesses: Vec<i64>,
}

#[derive(Deserialize)]
pub struct DocDef {
    #[allow(dead_code)]
    pub words: Vec<String>,
    #[allow(dead_code)]
    pub spaces: Vec<bool>,
}

/// Rebuild the ParserModel from dumped PrecomputableAffine + upper params.
pub fn build_model(s: &Statics) -> ParserModel {
    let n_op = s.n_o * s.n_p;
    let mut lower_w = Array2::<f32>::zeros((s.lower_w.len() * n_op, s.tokvecs[0].len()));
    for (f, odim) in s.lower_w.iter().enumerate() {
        for (o, pdim) in odim.iter().enumerate() {
            for (p, idim) in pdim.iter().enumerate() {
                for (i, &v) in idim.iter().enumerate() {
                    lower_w[[f * n_op + o * s.n_p + p, i]] = v;
                }
            }
        }
    }
    let mut lower_pad = Array2::<f32>::zeros((s.lower_pad.len(), s.lower_pad[0].len()));
    for (f, row) in s.lower_pad.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            lower_pad[[f, c]] = v;
        }
    }
    let mut lower_b = Array2::<f32>::zeros((s.lower_b.len(), s.lower_b[0].len()));
    for (o, row) in s.lower_b.iter().enumerate() {
        for (p, &v) in row.iter().enumerate() {
            lower_b[[o, p]] = v;
        }
    }
    let (upper_w, upper_b) = if s.has_upper {
        let mut w = Array2::<f32>::zeros((s.upper_w.as_ref().unwrap().len(), s.n_o));
        for (r, row) in s.upper_w.as_ref().unwrap().iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                w[[r, c]] = v;
            }
        }
        (Some(w), Some(s.upper_b.as_ref().unwrap().clone()))
    } else {
        (None, None)
    };
    ParserModel {
        tok2vec: None,
        n_f: s.n_f,
        n_o: s.n_o,
        n_p: s.n_p,
        lower_w: Some(lower_w),
        lower_pad: Some(lower_pad),
        lower_b: Some(lower_b),
        activation: spacy_syntax::activation_for(s.n_p, s.has_upper),
        upper_w,
        upper_b,
        seen_classes: s.class_mask.clone(),
        n_classes: s.n_classes,
        cached: None,
    }
}

/// The fixture table is (n_tokens+1, nF, nO*nP) as a flat row-major Array2.
pub fn flatten_cached(layers: &[Vec<Vec<f32>>]) -> Array2<f32> {
    let n_tok1 = layers.len();
    let n_f = layers[0].len();
    let n_op = layers[0][0].len();
    let mut out = Array2::<f32>::zeros((n_tok1, n_f * n_op));
    for (t, fdim) in layers.iter().enumerate() {
        for (f, row) in fdim.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                out[[t, f * n_op + c]] = v;
            }
        }
    }
    out
}

pub fn assert_approx(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{name}[{i}]: got {g}, want {w} (diff {})",
            (g - w).abs()
        );
    }
}

pub fn tokvecs_matrix(s: &Statics) -> Array2<f32> {
    Array2::from_shape_vec(
        (s.tokvecs.len(), s.tokvecs[0].len()),
        s.tokvecs.iter().flatten().copied().collect(),
    )
    .unwrap()
}
