//! Port of the `doc.user_hooks` consult points that `spacy/tokens/doc.pyx`
//! itself reads at inference time. In Python the hooks are an untyped
//! `{str: callable}` dict consulted with `if "name" in self.user_hooks` at
//! these exact sites (doc.pyx line refs from v3.8.21):
//!
//! - `"sents"` — `Doc.sents` property (doc.pyx:927) and the
//!   `has_annotation("SENT_START")` special case (doc.pyx:463): a hook
//!   presence makes the doc count as fully sentence-annotated.
//! - `"similarity"` — `Doc.similarity` (doc.pyx:614).
//! - `"has_vector"` — `Doc.has_vector` (doc.pyx:661).
//! - `"vector"` — `Doc.vector` (doc.pyx:680).
//! - `"vector_norm"` — `Doc.vector_norm` (doc.pyx:709).
//!
//! The token-level (`user_token_hooks`: similarity/sentiment/has_vector/
//! vector/vector_norm — token.pyx) and span-level (`user_span_hooks`:
//! similarity/sent/sents/has_vector/vector/vector_norm — span.pyx) dicts are
//! not ported: the Rust `Token`/`Span` are borrowed views without their own
//! hook state. W109 (hooks excluded from serialization) has no analog: hooks
//! are never serialized.

use std::sync::Arc;

use crate::doc::{Doc, SimRef};

/// Sentence ranges yielded by the `sents` hook (token index range, like the
/// `Vec` returned by `Doc::sents`).
pub type SentsHook = Arc<dyn Fn(&Doc) -> Vec<(usize, usize)> + Send + Sync>;
pub type SimilarityHook = Arc<dyn Fn(&Doc, SimRef<'_>) -> f64 + Send + Sync>;
pub type HasVectorHook = Arc<dyn Fn(&Doc) -> bool + Send + Sync>;
pub type VectorHook = Arc<dyn Fn(&Doc) -> Vec<f32> + Send + Sync>;
pub type VectorNormHook = Arc<dyn Fn(&Doc) -> f64 + Send + Sync>;

/// The `user_hooks` subset consulted by doc.pyx. All hooks default to None
/// (`{}` in Python).
#[derive(Default, Clone)]
pub struct Hooks {
    pub sents: Option<SentsHook>,
    pub similarity: Option<SimilarityHook>,
    pub has_vector: Option<HasVectorHook>,
    pub vector: Option<VectorHook>,
    pub vector_norm: Option<VectorNormHook>,
}

impl Hooks {
    /// `any(self.user_hooks)` — whether any hook is installed.
    pub fn any(&self) -> bool {
        self.sents.is_some()
            || self.similarity.is_some()
            || self.has_vector.is_some()
            || self.vector.is_some()
            || self.vector_norm.is_some()
    }

    /// `"name" in self.user_hooks`.
    pub fn contains(&self, name: &str) -> bool {
        match name {
            "sents" => self.sents.is_some(),
            "similarity" => self.similarity.is_some(),
            "has_vector" => self.has_vector.is_some(),
            "vector" => self.vector.is_some(),
            "vector_norm" => self.vector_norm.is_some(),
            _ => false,
        }
    }
}

impl std::fmt::Debug for Hooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hooks")
            .field("sents", &self.sents.is_some())
            .field("similarity", &self.similarity.is_some())
            .field("has_vector", &self.has_vector.is_some())
            .field("vector", &self.vector.is_some())
            .field("vector_norm", &self.vector_norm.is_some())
            .finish()
    }
}
