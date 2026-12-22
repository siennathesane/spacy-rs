//! spacy-pymorphy — Rust port of the pymorphy3 2.0.6 inference engine plus
//! the pymorphy3 branch of spaCy's `RussianLemmatizer`
//! (`spacy/lang/ru/lemmatizer.py`, inherited by `UkrainianLemmatizer`).
//!
//! This is the lemmatizer backend of ru_core_news_{sm,md,lg} and
//! uk_core_news_sm (`[components.lemmatizer] factory="lemmatizer"
//! mode="pymorphy3"` in their config.cfg). The models do NOT ship
//! dictionaries: the lemmatizer constructs `pymorphy3.MorphAnalyzer(lang=...)`
//! which loads the compiled OpenCorpora dictionaries from the pip packages
//! `pymorphy3-dicts-ru` / `pymorphy3-dicts-uk`
//! (`site-packages/pymorphy3_dicts_<lang>/data/`).
//!
//! Ported pieces (Python ground truth under `.venv/lib/python3.12/site-packages`):
//!   - `dawg.py`     <- dawg_python (DAWG-Python 0.9): darts-clone units,
//!     guide+completer, RecordDAWG base64 payloads, similar_items with
//!     char replaces (ё/е, г/ґ), IntCompletionDAWG
//!   - `opencorpora_dict/{storage,wrapper}.py` <- dict.rs
//!   - `units/*.py`  <- analyzer.rs (the default DEFAULT_UNITS stacks)
//!   - `analyzer.py` <- analyzer.rs (parse flow + ProbabilityEstimator)
//!   - `tagset.py`   <- tag.rs (OpencorporaTag subset)
//!   - `shapes.py`   <- shapes.rs
//!   - `lang/{ru,uk}/config.py`, `lang/uk/_prefixes.py` <- lang.rs
//!   - `spacy/lang/ru/lemmatizer.py` <- lemmatize.rs
//!
//! Wire-in (spacy-pipeline owns the `Lemmatizer` component; not patched here
//! because the file carries concurrent edits — the wiring is three spots):
//!
//! 1. `crates/spacy-pipeline/Cargo.toml`: add `spacy-pymorphy = { workspace = true }`.
//! 2. `crates/spacy-pipeline/src/lemmatizer.rs`:
//!    - add `LemmaMode::Pymorphy3` (unit variant; the analyzer lives on the
//!      pipe: `pub pymorphy: Option<Arc<spacy_pymorphy::PymorphyAnalyzer>>`,
//!      init `None` in `with_flavor`),
//!    - in `Pipe for Lemmatizer::process`, add a `LemmaMode::Pymorphy3` arm
//!      inside the existing cache block (the (orth, pos, morph) cache is
//!      valid — Python's Lemmatizer caches the same key):
//!      ```ignore
//!      LemmaMode::Pymorphy3 => self
//!          .pymorphy
//!          .as_ref()
//!          .ok_or_else(|| Error::Component("pymorphy3 analyzer missing".into()))?
//!          .pymorphy3_lemmatize_candidates(doc.word(i), &univ_pos, &morph),
//!      ```
//! 3. `crates/spacy-pipeline/src/package.rs`, `"lemmatizer"` factory match:
//!    ```ignore
//!    "pymorphy3" => {
//!        // Python: MorphAnalyzer(lang=vocab.lang); dictionary dir resolves
//!        // via SPACY_PYMORPHY_DICTS_<LANG> / SPACY_PYTHON_SITE_PACKAGES /
//!        // workspace .venv (see PymorphyAnalyzer::for_lang).
//!        let analyzer = spacy_pymorphy::PymorphyAnalyzer::for_lang(&vocab.lang)?;
//!        let overwrite = config.get_bool_or(&format!("components.{name}"), "overwrite", false);
//!        let mut lem = Lemmatizer::with_flavor(
//!            name, LemmaMode::Pymorphy3, overwrite,
//!            /* unused tables */ LemmaTables::default(),
//!            RuleFlavor::default(),
//!        );
//!        lem.pymorphy = Some(Arc::new(analyzer));
//!        Component::Lemmatizer(lem)
//!    }
//!    ```
//!    (mode="pymorphy3" never reads lookup tables — spaCy's
//!    `get_lookups_config("pymorphy3")` returns `([], [])`.) spaCy applies
//!    `lemmatize(token)[0]`, which `Pipe::process` already does via
//!    `candidates.first()`.

pub mod analyzer;
pub mod dawg;
pub mod dict;
pub mod lang;
pub mod lemmatize;
pub mod shapes;
pub mod tag;

use std::collections::HashSet;

/// Flat error type (house style: no anyhow/thiserror).
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    BadDictionary(String),
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::BadDictionary(why) => write!(f, "bad dictionary: {why}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One parse result, mirroring `pymorphy3.analyzer.Parse`
/// (word, tag, normal_form, score) with `is_known` precomputed
/// (`Parse.is_known` property in Python).
#[derive(Debug, Clone, PartialEq)]
pub struct Parse {
    /// The (possibly ё/ґ-restored) word this parse is for.
    pub word: String,
    /// OpenCorpora tag string, e.g. "NOUN,anim,masc sing,nomn".
    pub tag: String,
    /// Dictionary normal form.
    pub normal_form: String,
    /// Unit score, or P(t|w) probability when the dicts ship the estimator
    /// (ru) and the estimate is available.
    pub score: f64,
    /// `word_is_known(parse.word)`.
    pub is_known: bool,
}

/// Re-export for callers that only need the lemma-candidate API.
pub use analyzer::PymorphyAnalyzer;
pub use lemmatize::oc2ud;

/// Convenience: unique normal forms of a word (`morph.normal_forms`).
impl PymorphyAnalyzer {
    pub fn normal_forms(&self, word: &str) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for p in self.parse(word) {
            if seen.insert(p.normal_form.clone()) {
                out.push(p.normal_form);
            }
        }
        out
    }
}
