//! Transition-based parsing state systems: arc-eager dependency parser,
//! Bilu-Moore NER, tagger glue. Port of
//! `spacy/pipeline/_parser_internals/{_state,stateclass,arc_eager,ner,
//! transition_system}.pyx`, the greedy inference paths of
//! `spacy/pipeline/{transition_parser,dep_parser,ner,tagger}.pyx`, and the
//! step-model scoring of `spacy/ml/parser_model.pyx`, spaCy v3.8.21.
//!
//! Greedy decoding (argmax move) and beam decoding (`crate::beam`: thinc
//! `Beam` + `_beam_utils.BeamBatch`, exposed via
//! `TransitionParser::parse_beam` / `EntityRecognizer::recognize_beam` and
//! their `*_with_scores` variants). All inference paths are differentially
//! tested against the real spaCy systems (see `tests/`).
//!
//! # Seams
//!
//! * The scaffold's `model: Arc<Layer>` placeholders were replaced with the
//!   faithful `spacy.TransitionBasedParser.v2` shape:
//!   [`ParserModel`] { tok2vec `Option<Arc<Layer>>`, PrecomputableAffine
//!   weights + pad + bias, upper Linear, seen-class mask, precomputed
//!   (n_tokens+1, nF, nO*nP) feature table }. The tagger keeps a plain
//!   `Option<Arc<Layer>>` (chain(tok2vec, softmax)).
//! * spacy-nn's `Layer::forward` is not ported yet, so tok2vec paths return
//!   [`Error::Unsupported`] rather than panicking; every component has a
//!   `*_with_scores` variant taking per-round scores, which is fully
//!   functional today (and is the seam spacy-pipeline can compile against).
//! * Label ids are raw `HashT`s throughout; the state machines never touch
//!   the string store (production constructors accept an interner closure).

pub mod arc_eager;
pub mod beam;
pub mod greedy;
pub mod model;
pub mod ner;
pub mod nonproj;
pub mod parser;
pub mod prof;
pub mod state;
pub mod tagger;
pub mod transition;

pub use arc_eager::{ArcEager, BREAK, LEFT, MOVE_NAMES, N_MOVES, REDUCE, RIGHT, SHIFT};
pub use beam::{beam_loop_with_observer, beam_parse_states, Beam};
pub use greedy::{arg_max_if_valid, greedy_loop};
pub use model::{activation_for, Activation, ParserModel};
pub use ner::{BiluMooreNer, BEGIN, IN, LAST, MISSING, MOVE_NAMES as NER_MOVE_NAMES, OUT, UNIT};
pub use nonproj::{deprojectivize, DEPROJ_LABEL_SEP};
pub use parser::{EntityRecognizer, TransitionParser};
pub use state::{State, TokenPreset, TokenPresets};
pub use tagger::Tagger;
pub use transition::{Move, Transition, TransitionSystem};

/// Convenience alias for the serialized model seam (see module docs).
pub type ModelLayer = std::sync::Arc<spacy_nn::Layer>;

/// Flat error type. Hand-rolled on purpose: no anyhow/thiserror, no error
/// trees — new failure modes become new variants here.
#[derive(Debug)]
pub enum Error {
    Nn(spacy_nn::Error),
    /// A move kind outside the system's encoding.
    UnknownMoveKind(u32),
    /// A move name that is not in MOVE_NAMES.
    UnknownMoveName(String),
    /// A label string not present in the string store (strict lookup path).
    UnknownLabel(String),
    /// No (move, label) row for a looked-up name.
    UnknownTransition(String),
    /// A state invariant was violated (out-of-range arc, feature id, ...).
    BadState(String),
    /// A beam invariant was violated (zero width / class count, a non-done
    /// beam with no unfinished state, an advance that produced no
    /// candidates).
    BadBeam(String),
    /// Parameter shapes disagree.
    ShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
    /// Feature not supported by this port (incl. pending spacy-nn pieces).
    Unsupported(String),
    Todo(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Nn(e) => write!(f, "nn error: {e}"),
            Error::UnknownMoveKind(k) => write!(f, "unknown move kind {k}"),
            Error::UnknownMoveName(name) => write!(f, "unknown move name: {name}"),
            Error::UnknownLabel(label) => write!(f, "unknown label: {label}"),
            Error::UnknownTransition(name) => write!(f, "unknown transition: {name}"),
            Error::BadState(why) => write!(f, "bad state: {why}"),
            Error::BadBeam(why) => write!(f, "bad beam: {why}"),
            Error::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Todo(what) => write!(f, "not ported yet: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<spacy_nn::Error> for Error {
    fn from(e: spacy_nn::Error) -> Self {
        Error::Nn(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
