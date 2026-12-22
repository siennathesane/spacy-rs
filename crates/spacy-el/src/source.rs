//! Candidate generation: the [`CandidateSource`] trait boundary and the
//! bundled-KB default implementation ([`KbCandidateSource`]).
//!
//! This trait is the pluggability contract for external candidate stores.
//! The spaCy-default path is the bundled KB file (`kb/` inside an
//! entity_linker package, spaCy `InMemoryLookupKB`); a future OpenSearch
//! crate implements the same trait and slots into the pipeline via
//! `EntityLinker::with_candidate_source`-style construction — no other code
//! changes.
//!
//! ## `CandidateSource` contract (for external implementations)
//!
//! - **Alias matching is EXACT.** spaCy resolves the alias to a `u64` string
//!   hash (`span.text` verbatim — no lowercasing, no normalization, no
//!   stripping; `kb_in_memory.get_alias_candidates` hashes via
//!   `vocab.strings`). An external store MUST return candidates only for
//!   byte-identical mention text; near-match behavior is not defined here
//!   and would silently diverge from Python.
//! - **`candidates(alias)` returns the candidate list for one alias.** Empty
//!   for an unknown alias. The ORDER is the source's stored candidate order
//!   (bundled KB: insertion order of the alias's `(entry_index, prob)`
//!   pairs). Python's `EntityLinker.predict` shuffles the candidate list
//!   with the global `random` module before scoring (only tie-breaking is
//!   affected — the score VALUES are order-independent); this port keeps the
//!   stored order and picks the first maximum, which is observably identical
//!   whenever scores are distinct. Implementations with nondeterministic
//!   order must therefore ensure score-distinctness for deterministic
//!   linking, exactly like Python must.
//! - **`Candidate.prior_prob`** is P(entity | alias) — the KB prior. The
//!   component zeroes these out at scoring time when the pipe runs with
//!   `incl_prior=false`; sources must not do that themselves.
//! - **`Candidate.entity_vector`** must be exactly
//!   `entity_vector_length()` long. The component computes cosine
//!   similarity against the context encoding when `incl_context=true`.
//! - **`get_vector(entity)`** mirrors `KnowledgeBase.get_vector`: the
//!   entity's vector, or a zero vector of `entity_vector_length()` for an
//!   unknown entity (used by the training-side loss; inference only reads
//!   vectors through candidates).
//! - **`get_prior_prob(entity, alias)`** mirrors `KnowledgeBase
//!   .get_prior_prob`: P(entity | alias) or 0.0 when the pair is unknown.
//! - **Counts/setters** (`get_size_*`, `get_*_strings`, `contains_*`) exist
//!   for parity tooling and KB validation (`validate_kb` → empty source
//!   errors like E139 at construction).
//! - Thread-safety: `Send + Sync` — the component holds
//!   `Arc<dyn CandidateSource>`.
//! - Failure mode: lookups are infallible (missing data → empty/zero/0.0);
//!   construction-time problems surface as `spacy_el::Error`.

use std::sync::Arc;

use spacy_strings::HashT;

use crate::kb::KnowledgeBase;

/// One (alias, entity) candidate pair — port of `spacy/kb/candidate.pyx`
/// (the `Candidate` class). `entity_hash`/`alias_hash` are the spaCy string
/// hashes; the `*_string` fields are the resolved forms (Python resolves
/// them lazily through `kb.vocab.strings`; the Rust struct carries both).
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Hash of the entity's KB ID/name (`Candidate.entity`).
    pub entity_hash: HashT,
    /// ID/name of this entity in the KB (`Candidate.entity_`).
    pub entity_string: String,
    /// Corpus frequency of the entity (`Candidate.entity_freq`).
    pub entity_freq: f32,
    /// Dense entity vector (`Candidate.entity_vector`).
    pub entity_vector: Vec<f32>,
    /// Hash of the alias (`Candidate.alias`).
    pub alias_hash: HashT,
    /// The original alias text (`Candidate.alias_`).
    pub alias_string: String,
    /// P(entity | alias) (`Candidate.prior_prob`).
    pub prior_prob: f32,
}

/// Candidate-generation boundary (see the module docs for the full
/// contract). Port of the `get_candidates` / `get_candidates_batch`
/// callables + `KnowledgeBase` lookup surface, abstracted over the store.
pub trait CandidateSource: Send + Sync {
    /// The entity vector width all candidates must carry.
    fn entity_vector_length(&self) -> usize;

    /// Candidates for one alias (the mention text, verbatim). Empty for an
    /// unknown alias. Order: the source's stored order (see module docs).
    fn candidates(&self, alias: &str) -> Vec<Candidate>;

    /// `KnowledgeBase.get_vector`: entity vector, zero vector when unknown.
    fn get_vector(&self, entity: &str) -> Vec<f32>;

    /// `KnowledgeBase.get_prior_prob`: P(entity | alias), 0.0 when unknown.
    fn get_prior_prob(&self, entity: &str, alias: &str) -> f32;

    /// `KnowledgeBase.contains_entity`.
    fn contains_entity(&self, entity: &str) -> bool;

    /// `KnowledgeBase.contains_alias`.
    fn contains_alias(&self, alias: &str) -> bool;

    /// `get_size_entities`.
    fn get_size_entities(&self) -> usize;

    /// `get_size_aliases`.
    fn get_size_aliases(&self) -> usize;

    /// `get_entity_strings` (any order; parity tooling compares sets).
    fn get_entity_strings(&self) -> Vec<String>;

    /// `get_alias_strings` (any order; parity tooling compares sets).
    fn get_alias_strings(&self) -> Vec<String>;

    /// `is_empty` (default: no entities — the E139 `validate_kb` state).
    fn is_empty(&self) -> bool {
        self.get_size_entities() == 0
    }
}

/// The bundled-KB default: a loaded [`KnowledgeBase`] behind the trait
/// (spaCy-default `InMemoryLookupKB` path).
pub struct KbCandidateSource {
    kb: KnowledgeBase,
}

impl KbCandidateSource {
    /// Wrap a loaded KB.
    pub fn new(kb: KnowledgeBase) -> KbCandidateSource {
        KbCandidateSource { kb }
    }

    /// Load a KB directory (the `kb/` dir of an entity_linker package:
    /// `contents` + `strings.json`) over `vocab` — the
    /// `spacy.ml.models.entity_linker.load_kb` analog.
    pub fn from_disk(
        vocab: Arc<spacy_core::Vocab>,
        path: impl AsRef<std::path::Path>,
    ) -> crate::Result<KbCandidateSource> {
        let mut kb = KnowledgeBase::new(vocab, 1);
        kb.from_disk(path)?;
        Ok(KbCandidateSource { kb })
    }

    /// The underlying KB (for tests / introspection).
    pub fn kb(&self) -> &KnowledgeBase {
        &self.kb
    }
}

impl CandidateSource for KbCandidateSource {
    fn entity_vector_length(&self) -> usize {
        self.kb.entity_vector_length
    }

    fn candidates(&self, alias: &str) -> Vec<Candidate> {
        self.kb.get_alias_candidates(alias)
    }

    fn get_vector(&self, entity: &str) -> Vec<f32> {
        self.kb.get_vector(entity)
    }

    fn get_prior_prob(&self, entity: &str, alias: &str) -> f32 {
        self.kb.get_prior_prob(entity, alias)
    }

    fn contains_entity(&self, entity: &str) -> bool {
        self.kb.contains_entity(entity)
    }

    fn contains_alias(&self, alias: &str) -> bool {
        self.kb.contains_alias(alias)
    }

    fn get_size_entities(&self) -> usize {
        self.kb.get_size_entities()
    }

    fn get_size_aliases(&self) -> usize {
        self.kb.get_size_aliases()
    }

    fn get_entity_strings(&self) -> Vec<String> {
        self.kb.get_entity_strings()
    }

    fn get_alias_strings(&self) -> Vec<String> {
        self.kb.get_alias_strings()
    }
}
