//! spaCy user-facing pattern matching: `Matcher` and `PhraseMatcher`.
//! Port of `spacy/matcher/matcher.pyx`, `spacy/matcher/phrasematcher.pyx`,
//! `spacy/matcher/levenshtein.pyx` (+ the vendored `polyleven.c` bounded
//! distance) and the preshed `MapStruct` cell layout the PhraseMatcher trie
//! depends on for iteration order. spaCy v3.8.21 (commit cb8edd439).
//!
//! Ported exactly:
//! - the `find_matches` / `transition_states` / `finish_states` state machine,
//!   including state ordering (which drives match order), the RETRY family of
//!   quantifier actions, `!` negation, `?` MATCH_DOUBLE emission, dedup on
//!   `(id, start, end)` and the skip of 0-length matches;
//! - quantifier expansion of `OP` (`+` = ONE + ZERO_PLUS, `{n,m}` = n×ONE +
//!   (m-n)×ZERO_ONE, `{n}` = n×ONE, `{,m}`, `{n,}`, `*`, `?`, `!`);
//! - attribute resolution through the string store (`TEXT` → `ORTH`,
//!   `IS_SENT_START` → `SENT_START`, `_`-suffixed names are NOT supported in
//!   v3.8.21 — the pydantic schema and `_get_attr_values` both reject them);
//! - value operators `IN`, `NOT_IN`, `IS_SUBSET`, `IS_SUPERSET`,
//!   `INTERSECTS`, `REGEX`, the `FUZZY`..`FUZZY9` family (threshold `-1` =
//!   `max(2, round(0.3 * len(pattern)))`, banker's rounding), and the
//!   `== != >= <= > <` comparisons on numeric attributes;
//! - `greedy="FIRST"/"LONGEST"` per-key post-filtering with token marking;
//! - the `on_match` callback seam (post-filter loop order, as in Python);
//! - `PhraseMatcher` over a preshed-compatible trie: child and terminal maps
//!   reproduce the exact `map_set` slot/probe/resize behavior of preshed's
//!   `maps.pyx` so multi-label terminal iteration order matches byte-for-byte;
//! - `Matcher` missing-annotation errors (E155) driven by `_seen_attrs`
//!   gathered from direct (non-predicate) attribute values only.
//!
//! Deliberate gaps (documented, none affect en_core_web_sm inference):
//! - `_` extension attributes (`token._.foo` patterns) are rejected: the Rust
//!   `Doc` has no extension machinery;
//! - `with_alignments=True` is not ported (diagnostics-only API);
//! - `Matcher.pipe` (deprecated) is not ported;
//! - v3.8.21 `Matcher` has no `to_bytes`/`from_bytes` (serialization goes
//!   through pickle `__reduce__`, which callbacks make non-portable); this
//!   crate provides JSON rules round-tripping instead, plus msgpack ingest of
//!   the EntityRuler `{"label", "pattern"}` format its `to_bytes` writes.

pub mod attrs;
pub mod levenshtein;
pub mod matcher;
pub mod pattern;
pub mod phrase;
pub mod preshed;

pub use attrs::{attr_id, token_matcher_attr, token_struct_attr, IDS};
pub use matcher::{Greedy, Match, MatchCallback, Matcher};
pub use pattern::{AttrName, SpecValue, TokenPattern, TokenSpec};
pub use phrase::PhraseMatcher;

/// The `attr_t` / `hash_t` value type (uint64).
pub type HashT = spacy_strings::HashT;

/// Rule key: string (normalized through the string store — reserved symbol
/// names resolve to their symbol IDs, so `"NOUN"` == `92`) or raw int, like
/// Python's `Union[str, int]` keys.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MatchKey {
    Str(String),
    Int(i64),
}

impl MatchKey {
    pub fn str(s: impl Into<String>) -> MatchKey {
        MatchKey::Str(s.into())
    }
}

impl From<&str> for MatchKey {
    fn from(s: &str) -> MatchKey {
        MatchKey::Str(s.to_string())
    }
}

impl From<String> for MatchKey {
    fn from(s: String) -> MatchKey {
        MatchKey::Str(s)
    }
}

impl From<i64> for MatchKey {
    fn from(i: i64) -> MatchKey {
        MatchKey::Int(i)
    }
}

impl std::fmt::Display for MatchKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatchKey::Str(s) => write!(f, "{s}"),
            MatchKey::Int(i) => write!(f, "{i}"),
        }
    }
}

/// Flat error type for the matcher crate. Hand-rolled on purpose: no
/// anyhow/thiserror, no nested error trees.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(String),
    /// spaCy E012: empty token pattern.
    EmptyPattern(MatchKey),
    /// spaCy E011: invalid quantifier OP string.
    BadOp(String),
    /// spaCy E152: attribute name not supported for token patterns.
    UnknownAttr(String),
    /// spaCy E153: unsupported value type for an attribute.
    BadValue { attr: String, vtype: String },
    /// pydantic schema rejection (MatchPatternError): the pattern does not
    /// conform to `TokenPatternSchema` (`validate=True`).
    PatternValidation { key: String, index: usize, reason: String },
    /// spaCy E947: greedy filter must be FIRST or LONGEST.
    BadGreedy(String),
    /// spaCy E175 (Matcher.remove) / KeyError (PhraseMatcher.remove).
    MissingKey(String),
    /// spaCy E155: annotation missing for an attribute used in patterns.
    MissingAnnotation { pipe: &'static str, attr: String },
    /// spaCy E154-adjacent: int key out of range for `attr_t`.
    KeyOutOfRange(i64),
    /// Regex compile failure (Python would raise at `re.compile`).
    BadRegex(String),
    /// Feature the port does not support (`_` extension attributes, PhraseMatcher
    /// int keys, ...). Each is accepted by Python in some mode.
    Unsupported(String),
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::EmptyPattern(key) => {
                write!(f, "E012: Cannot add pattern for '{key}': empty token pattern")
            }
            Error::BadOp(op) => write!(
                f,
                "E011: The operator {op:?} is not supported in token patterns. Supported operators: + * ? ! {{n}} {{n,m}} {{n,}} {{,m}}"
            ),
            Error::UnknownAttr(attr) => write!(
                f,
                "E152: The attribute {attr} is not supported for token patterns."
            ),
            Error::BadValue { attr, vtype } => {
                write!(f, "E153: Value type {vtype:?} not supported for attr {attr}")
            }
            Error::PatternValidation { key, index, reason } => {
                write!(f, "Invalid token patterns for matcher rule '{key}' (pattern {index}): {reason}")
            }
            Error::BadGreedy(g) => {
                write!(f, "E947: Expected 'FIRST' or 'LONGEST' for greedy argument, received: {g:?}")
            }
            Error::MissingKey(key) => write!(f, "E175: Cannot remove matcher rule '{key}': not found"),
            Error::MissingAnnotation { pipe, attr } => {
                write!(f, "E155: The pipeline component '{pipe}' is required to set the attribute '{attr}' used by the matcher, but the doc has no such annotation")
            }
            Error::KeyOutOfRange(k) => {
                write!(f, "E154: Matcher key {k} does not fit in attr_t (uint64)")
            }
            Error::BadRegex(e) => write!(f, "bad regex: {e}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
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
