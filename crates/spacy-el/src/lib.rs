//! spaCy entity-linking support: the `InMemoryLookupKB` knowledge-base
//! container (exact on-disk format), candidate generation and the
//! [`CandidateSource`] pluggability boundary. Port of spaCy v3.8.21
//! `spacy/kb/{kb,kb_in_memory,candidate}.pyx` (inference parts).
//!
//! The bundled-KB loader ([`KbCandidateSource`] over [`KnowledgeBase`]) is
//! the spaCy-default path (`spacy.EmptyKB.v2` + `kb.to_disk`/`from_disk`).
//! Candidate lookup is abstracted behind [`CandidateSource`] from day one so
//! an external store (OpenSearch) can slot in as a future crate implementing
//! the same trait — see the trait docs for the exact contract.
//!
//! Format spec (KB dir written by `KnowledgeBase.to_disk`, the `kb/` dir of
//! an entity_linker package):
//! - `contents` — raw little-endian binary (NOT msgpack):
//!   1. `int64` nr_entities (count of real entities; the internal index-0
//!      dummy row is not counted),
//!   2. `int64` entity_vector_length,
//!   3. the vectors table rows in internal order, each row
//!      `entity_vector_length` x `f32` (rows are written as-is; the
//!      from_disk path allocates `nr_entities + 1` rows where the extra row
//!      stays EMPTY and therefore writes zero bytes — see `kb.rs`),
//!   4. nr_entities entry records: `u64` entity_hash (murmur64a of the
//!      UTF-8 entity id string), `f32` freq, `i32` vector_index,
//!   5. `int64` nr_aliases,
//!   6. per alias: `u64` alias_hash + `int64` candidate_length, then
//!      candidate_length x (`i64` entry_index, `f32` prior_prob).
//! - `strings.json` — the vocab string store (JSON array).
//!
//! Hashes are spaCy string hashes (`spacy_strings::hash_string`); entity and
//! alias hashes resolve through the SAME string store as the pipeline vocab.
//!
//! Deviations (documented gaps): `to_bytes`/`from_bytes` (the srsly-json
//! twin of the binary format) is not ported — packages always use the disk
//! format; `add_entity`/`add_alias` duplicate handling mirrors Python's
//! skip-with-warning as a quiet skip; feats_row stays -1 (features table is
//! unimplemented in spaCy too).

pub mod kb;
pub mod source;

pub use kb::KnowledgeBase;
pub use source::{Candidate, CandidateSource, KbCandidateSource};

use std::sync::Arc;
use spacy_core::Vocab;

/// Flat error type. Hand-rolled on purpose: no anyhow/thiserror, no error
/// trees — new failure modes become new variants here.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    BadKb(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::BadKb(why) => write!(f, "bad knowledge base: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Create an empty `InMemoryLookupKB` over the vocab (spaCy
/// `InMemoryLookupKB(vocab, entity_vector_length)`; the `spacy.EmptyKB.v2`
/// factory analog).
pub fn empty_kb(vocab: Arc<Vocab>, entity_vector_length: usize) -> KnowledgeBase {
    KnowledgeBase::new(vocab, entity_vector_length)
}
