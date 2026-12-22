//! Core data model: Vocab, Lexeme, Doc, Token, Span, Morphology.
//! Port of `spacy/tokens/doc.pyx`, `token.pyx`, `span.pyx`, `lexeme.pyx`,
//! `spacy/vocab.pyx`, `spacy/morphology.pyx`, `spacy/lang/lex_attrs.py` —
//! spaCy v3.8.21.
//!
//! Inference-only port: no training state, no backprop.

pub mod doc;
pub mod extensions;
pub mod hooks;
pub mod lex_attrs;
pub mod lex_attrs_data;
pub mod morphology;
pub mod msgpack;
pub mod py_unicode;
pub mod serialize;
pub mod span_group;
pub mod syntax_iterators;
pub mod vocab;

pub use doc::{Doc, DocAttr, Ent, SimRef, Span, Token};
pub use extensions::{ExtType, ExtValue, Extension, UserKey};
pub use hooks::Hooks;
pub use lex_attrs_data::{BASE_NORMS, EN_NUM_WORDS, EN_ORDINAL_WORDS, EN_STOP_WORDS, TLDS, URL_PATTERN};
pub use morphology::{Morphology, TagMap};
pub use serialize::{DocBin, DOCBIN_ALL_ATTRS};
pub use span_group::{AttrValue, SpanData, SpanGroup, SpanGroups, SpanGroupsValue};
pub use spacy_strings::{hash_string, get_string_id, HashT, StringStore};
pub use vocab::{derive_lexeme, Lexeme, LexFlags, Lookups, Vocab};

/// UNSET value used by spaCy for tag/pos/lemma/morph/dep arrays (see
/// doc.pyx: attrs default 0 which is the empty string's hash). What 0 means
/// per attribute:
/// - tag/lemma/dep: unset, string accessors render `""` (`strings[0] == ""`)
/// - pos: `NO_TAG` (0), `pos_` renders `""`
/// - morph: unset (0), `morph_` renders `""`; note an explicitly *empty*
///   morph analysis is stored as the `_` symbol (456), which also renders
///   `""` (see `Morphology::EMPTY_MORPH`)
/// - ent_iob: `""` (unset) — 1=I, 2=O, 3=B
/// - ent_type: unset; 3 (B) with type 0 means "blocked"
/// - sent_start: 0 = unset (`is_sent_start` → None)
pub const UNSET: HashT = 0;

/// Port of `spacy.parts_of_speech` IDS: coarse POS stored as these enum
/// values (== the symbol IDs of the POS names, 84..103).
pub const POS_IDS: &[(&str, HashT)] = &[
    ("", 0),
    ("ADJ", 84),
    ("ADP", 85),
    ("ADV", 86),
    ("AUX", 87),
    ("CONJ", 88),
    ("CCONJ", 89),
    ("DET", 90),
    ("INTJ", 91),
    ("NOUN", 92),
    ("NUM", 93),
    ("PART", 94),
    ("PRON", 95),
    ("PROPN", 96),
    ("PUNCT", 97),
    ("SCONJ", 98),
    ("SYM", 99),
    ("VERB", 100),
    ("X", 101),
    ("EOL", 102),
    ("SPACE", 103),
];

/// `parts_of_speech.IDS.get(pos_name)` — uppercase-insensitive like the
/// Python dict lookup callers (callers upper() first where needed).
pub fn pos_id(pos_name: &str) -> Option<HashT> {
    POS_IDS.iter().find(|(n, _)| *n == pos_name).map(|(_, id)| *id)
}

/// Flat error type for the core data model. Hand-rolled on purpose: no
/// anyhow/thiserror, no nested error trees.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(String),
    /// spaCy E030: sentence boundaries unset (`doc.sents`).
    SentencesUnset,
    /// spaCy E093: ent_iob sequence has I without B.
    InvalidEntSpan(String),
    /// spaCy E1010: overlapping entity spans.
    OverlappingEnts(usize),
    /// spaCy E190: head index out of bounds.
    HeadOutOfBounds { index: usize, value: usize },
    /// spaCy E027/E189 etc.: mismatched array lengths.
    LengthMismatch { expected: usize, got: usize },
    /// spaCy E1014: DocBin data is not zlib msgpack (`.spacy`) format.
    DocBinFormat,
    /// spaCy E150-family: wire-format payload shape violations (doc bytes /
    /// DocBin containers).
    BadPayload(String),
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::SentencesUnset => {
                write!(f, "E030: Sentence boundaries unset. You can add them manually or use a model that sets them.")
            }
            Error::InvalidEntSpan(seq) => {
                write!(f, "E093: ent_iob sequence is inconsistent: {seq}")
            }
            Error::OverlappingEnts(i) => {
                write!(f, "E1010: Unable to set overlapping entities at token {i}.")
            }
            Error::HeadOutOfBounds { index, value } => {
                write!(f, "E190: Head index {value} for token {index} out of bounds.")
            }
            Error::LengthMismatch { expected, got } => {
                write!(f, "E027/E189: expected {expected} values, got {got}")
            }
            Error::DocBinFormat => write!(
                f,
                "E1014: Error loading DocBin data. It doesn't look like the data is in DocBin (.spacy) format."
            ),
            Error::BadPayload(why) => write!(f, "E150: {why}"),
            Error::Other(why) => write!(f, "{why}"),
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
        Error::Json(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
