//! Language/pipeline orchestration + confection config parsing + model
//! package loading. Port of `spacy/language.py`, `spacy/util.py`,
//! `confection` (pinned 1.3.4), spaCy v3.8.21.
//!
//! Module map:
//! - [`config`]: confection parser (Config::from_str, interpolation,
//!   validation, resolved-JSON parity view)
//! - [`msgpack`]: srsly msgpack decoding for package files
//! - [`tokenizer_state`]: the `tokenizer` file format (tokenizer.pyx)
//! - [`lookups`]: vocab/lemmatizer lookups.bin tables
//! - [`package`]: package file mapping + per-component constructors
//! - [`attributeruler`], [`lemmatizer`], [`morphologizer`], [`senter`],
//!   [`tok2vec`]: pipeline components owned here
//! - [`morph`]: UFEATS canonicalization (morphology.pyx string functions)
//! - [`nn_seam`]: scoring seam for components owned here (spacy-nn pending)

pub mod attributeruler;
pub mod config;
pub mod lemmatizer;
pub mod lookups;
pub mod morph;
pub mod morphologizer;
pub mod msgpack;
pub mod nn_seam;
pub mod package;
pub mod senter;
pub mod tok2vec;
pub mod tokenizer_state;

use spacy_core::{Doc, Vocab};
use std::path::Path;
use std::sync::Arc;

/// Flat error type. Hand-rolled on purpose: no anyhow/thiserror, no error
/// trees — new failure modes become new variants here.
#[derive(Debug)]
pub enum Error {
    Nn(spacy_nn::Error),
    Syntax(spacy_syntax::Error),
    Tokenizer(spacy_tokenizer::Error),
    Io(std::io::Error),
    Json(serde_json::Error),
    BadConfig(String),
    BadModel(String),
    Unsupported(String),
    /// Runtime failure inside a pipeline component (attribute ruler index
    /// errors, malformed morph strings, empty candidate lists, ...).
    Component(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Nn(e) => write!(f, "nn error: {e}"),
            Error::Syntax(e) => write!(f, "syntax error: {e}"),
            Error::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::BadConfig(why) => write!(f, "bad config: {why}"),
            Error::BadModel(why) => write!(f, "bad model package: {why}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Component(why) => write!(f, "component error: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<spacy_nn::Error> for Error {
    fn from(e: spacy_nn::Error) -> Self {
        Error::Nn(e)
    }
}

impl From<spacy_tokenizer::Error> for Error {
    fn from(e: spacy_tokenizer::Error) -> Self {
        Error::Tokenizer(e)
    }
}

impl From<spacy_syntax::Error> for Error {
    fn from(e: spacy_syntax::Error) -> Self {
        Error::Syntax(e)
    }
}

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

/// A parsed confection config (sections -> key -> value with types).
/// Sections keep file order; names are full dotted paths ("components.tagger").
#[derive(Debug, Clone, Default)]
pub struct Config {
    pub sections: Vec<(String, Vec<(String, ConfigValue)>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<ConfigValue>),
    /// Nested [a.b] style sections referenced by value (`${section}`).
    Section(String),
    /// JSON null (`null` / Python None).
    Null,
    /// Inline JSON object (`{"@tokenizers": "..."}` promises).
    Object(Vec<(String, ConfigValue)>),
}

impl Config {
    /// Parse a spaCy config.cfg string with confection semantics: section
    /// headers, key=value with typed inference (JSON values first, then
    /// Python literals True/False/None, then raw strings), `${...}`
    /// interpolation, section references. See [`config`].
    pub fn from_str(input: &str) -> Result<Config> {
        config::parse_config(input)
    }

    pub fn from_disk(path: impl AsRef<Path>) -> Result<Config> {
        Self::from_str(&std::fs::read_to_string(path)?)
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&ConfigValue> {
        self.sections
            .iter()
            .find(|(name, _)| name == section)
            .and_then(|(_, kv)| kv.iter().find(|(k, _)| k == key).map(|(_, v)| v))
    }

    /// Nested JSON view with section references expanded (used for parity
    /// tests against `confection.Config` dumps).
    pub fn to_resolved_value(&self) -> Result<serde_json::Value> {
        config::to_resolved_value(self)
    }
}

/// Anything that runs over a doc in pipeline order.
pub trait Pipe {
    fn name(&self) -> &str;
    fn process(&self, doc: &mut Doc) -> Result<()>;
}

/// Pipeline component built from a model package directory (e.g. tagger/).
pub enum Component {
    Tagger(spacy_syntax::Tagger),
    Parser(spacy_syntax::TransitionParser),
    Ner(spacy_syntax::EntityRecognizer),
    /// Shared upstream encoding component (factory "tok2vec").
    Tok2Vec(tok2vec::Tok2Vec),
    AttributeRuler(attributeruler::AttributeRuler),
    Lemmatizer(lemmatizer::Lemmatizer),
    Morphologizer(morphologizer::Morphologizer),
    /// SentenceRecognizer — disabled in en_core_web_sm; wired for other
    /// packages.
    Senter(senter::Senter),
}

impl Pipe for Component {
    fn name(&self) -> &str {
        match self {
            // Canonical factory names; instance names live in
            // Language.pipeline_names (spaCy allows renamed instances).
            Component::Tagger(_) => "tagger",
            Component::Parser(_) => "parser",
            Component::Ner(_) => "ner",
            Component::Tok2Vec(t) => &t.name,
            Component::AttributeRuler(a) => &a.name,
            Component::Lemmatizer(l) => &l.name,
            Component::Morphologizer(m) => &m.name,
            Component::Senter(s) => &s.name,
        }
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        match self {
            // The NN components need their tok2vec context (shared listener
            // tensor or feature ids), which Language::pipe supplies; direct
            // Pipe::process is only meaningful for the rule components.
            Component::Tagger(_) => Err(Error::Unsupported(
                "tagger needs its tok2vec input; run through Language::pipe".into(),
            )),
            Component::Parser(_) => Err(Error::Unsupported(
                "parser needs its tok2vec input; run through Language::pipe".into(),
            )),
            Component::Ner(_) => Err(Error::Unsupported(
                "ner needs its tok2vec input; run through Language::pipe".into(),
            )),
            Component::Tok2Vec(t) => t.process(doc),
            Component::AttributeRuler(a) => a.process(doc),
            Component::Lemmatizer(l) => l.process(doc),
            Component::Morphologizer(m) => m.process(doc),
            Component::Senter(s) => s.process(doc),
        }
    }
}

/// Port of `spacy.language.Language` (inference parts).
pub struct Language {
    pub vocab: Arc<Vocab>,
    pub tokenizer: spacy_tokenizer::Tokenizer,
    /// Active components in run order (config [nlp] pipeline minus
    /// disabled; tok2vec runs first as the shared upstream).
    pub pipeline: Vec<Component>,
    pub pipeline_names: Vec<String>,
    pub meta: serde_json::Value,
    /// Names of disabled components ([nlp] disabled; constructed nowhere —
    /// spaCy constructs disabled pipes but never runs them; we skip
    /// construction, which is observationally identical at inference).
    pub disabled: Vec<String>,
    /// The parsed package config.
    pub config: Config,
    /// Upstream tok2vec layers by component name (tok2vec sharing with
    /// tagger/parser listeners; see package::build_components).
    pub upstreams: std::collections::HashMap<String, Arc<spacy_nn::Layer>>,
}

impl Language {
    /// Load an installed spaCy model package directory (meta.json, config.cfg,
    /// tokenizer/, vocab/, component dirs). Port of Language.from_disk +
    /// spacy.util.load_model_from_path file mapping. See [`package`] for the
    /// per-file loader paths.
    pub fn load_model_dir(path: impl AsRef<Path>) -> Result<Language> {
        let path = path.as_ref();
        let layout = package::scan_layout(path)?;

        // meta.json (Language.from_disk deserialize_meta)
        let meta = match &layout.meta_json {
            Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
            None => serde_json::Value::Null,
        };

        // config.cfg -> confection parse (config.cfg is authoritative for
        // pipeline order, disabled set and lang; meta.json mirrors them)
        let cfg_path = layout.config_cfg.as_ref().ok_or_else(|| {
            Error::BadModel(format!("missing config.cfg in {}", path.display()))
        })?;
        let config = Config::from_disk(cfg_path)?;

        let pipeline_names_all = config
            .get_strings("nlp", "pipeline")
            .ok_or_else(|| Error::BadConfig("config [nlp] has no pipeline list".into()))?;
        let disabled = config.get_strings("nlp", "disabled").unwrap_or_default();
        let lang = config
            .get_str_or("nlp", "lang", "")
            .non_empty_or(|| Error::BadConfig("config [nlp] has no lang".into()))?;
        let active: Vec<String> = pipeline_names_all
            .iter()
            .filter(|n| !disabled.contains(n))
            .cloned()
            .collect();

        // Vocab: strings.json -> store; lookups.bin -> Vocab.lookups
        let mut vocab = Vocab::new();
        if let Some(strings_path) = &layout.strings_json {
            let bytes = std::fs::read(strings_path)?;
            let strings =
                spacy_strings::StringStore::from_strings_json(&bytes).map_err(Error::Json)?;
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            strings_mut.strings = strings;
        }
        if let Some(lookups_path) = &layout.vocab_lookups_bin {
            let bytes = std::fs::read(lookups_path)?;
            let value = msgpack::decode(&bytes)?;
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            lookups::load_vocab_lookups(&value, &mut strings_mut.lookups)?;
        }
        {
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            strings_mut.lang = lang;
        }

        // Tokenizer: language defaults first (en::rules()), then the
        // `tokenizer` file state overrides regexes + exceptions
        // (tokenizer.pyx from_disk). The tokenizer crate's
        // `from_serialized` produces exactly that final state; packages
        // without the file fall back to bare en rules.
        let tokenizer = match &layout.tokenizer_file {
            Some(p) => {
                let bytes = std::fs::read(p)?;
                spacy_tokenizer::Tokenizer::from_serialized(&vocab, &bytes)?
            }
            None => {
                spacy_tokenizer::Tokenizer::new(vocab.clone(), spacy_tokenizer::en::rules())
            }
        };

        // Components in active order; tok2vec runs first as the upstream.
        let (pipeline, upstreams) =
            package::build_components(&layout, &config, &active, &vocab)?;

        Ok(Language {
            vocab,
            tokenizer,
            pipeline,
            pipeline_names: active,
            meta,
            disabled,
            config,
            upstreams,
        })
    }

    /// Tokenize + run pipeline in order (Language.__call__, disable patterns
    /// not ported).
    ///
    /// Component wiring for en_core_web_sm's shape:
    /// - tok2vec runs first and encodes the doc once; the tensor (doc.tensor
    ///   equivalent) feeds the tagger (Tok2VecListener) downstream.
    /// - Tagger: listener model — scores = softmax over the shared tensor.
    /// - Parser: listener model — tokvecs feed the PrecomputableAffine state
    ///   scorer, driven through `parse_greedy_with_scores`.
    /// - Ner: EMBEDDED tok2vec chain inside its own blob — feature ids are
    ///   built from the doc (`nn_seam::feature_ids`) and run through
    ///   `ParserModel::tokvecs`.
    /// - Senter (disabled in sm): embedded tok2vec, argmax per token.
    /// - AttributeRuler / Lemmatizer / Morphologizer: `Pipe::process`.
    pub fn pipe(&self, text: &str) -> Result<Doc> {
        let mut doc = self.tokenizer.tokenize(text);
        // Shared upstream tensor (doc.tensor equivalent), produced by the
        // tok2vec component and consumed by listener models downstream.
        let mut shared_tokvecs: Option<ndarray::Array2<f32>> = None;
        for (name, comp) in self.pipeline_names.iter().zip(&self.pipeline) {
            match comp {
                Component::Tok2Vec(t) => {
                    let tensor = nn_seam::encode_docs(&t.model, &doc)?;
                    *t.cache.lock().map_err(|_| {
                        Error::Component("tok2vec cache poisoned".into())
                    })? = Some(tensor.clone());
                    shared_tokvecs = Some(tensor);
                }
                Component::Tagger(t) => {
                    let tokvecs = shared_tokvecs.as_ref().ok_or_else(|| {
                        Error::Component(format!(
                            "tagger '{name}' expects a tok2vec upstream listener tensor"
                        ))
                    })?;
                    let scores = t.scores(&spacy_nn::Input::Array2(tokvecs.clone()))?;
                    t.tag_with_scores(&mut doc, &scores)?;
                }
                Component::Parser(p) => self.run_parser(&mut doc, name, p, true)?,
                Component::Ner(n) => self.run_ner(&mut doc, name, n)?,
                other => other.process(&mut doc)?,
            }
        }
        Ok(doc)
    }

    /// Greedy arc-eager parse with the listener tensor feeding the state
    /// scorer (`parse_greedy_with_scores`; the cached-table path is the
    /// batched equivalent of the same math in spacy-syntax's predict_scores).
    fn run_parser(
        &self,
        doc: &mut Doc,
        name: &str,
        p: &spacy_syntax::TransitionParser,
        use_listener: bool,
    ) -> Result<()> {
        let Some(model) = &p.model else {
            return Err(Error::Component(format!(
                "parser '{name}' has no model"
            )));
        };
        let tokvecs = self.transition_tokvecs(doc, name, model, use_listener)?;
        let lower = lower_affine(model)?;
        let maxout = model.n_p >= 2;
        // ReLU only applies when nP < 2 and there is no upper layer
        // (spacy-nn PrecomputableAffine docs; sm parser: nP=2, upper Linear).
        let relu = model.n_p < 2 && model.upper_w.is_none();
        p.parse_greedy_with_scores(doc, |live: &[&spacy_syntax::State]| {
            let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
            let mut ids = vec![0i32; model.n_f];
            for st in live {
                st.set_context_tokens(&mut ids);
                state_ids.push(ids.iter().map(|&v| v as i64).collect());
            }
            let hiddens = lower.hidden_for_states(&tokvecs, &state_ids, maxout, relu)?;
            model.scores_from_hiddens(&hiddens)
        })
        .map_err(Error::Syntax)
    }

    /// Greedy Bilu-Moore NER with the embedded tok2vec chain.
    fn run_ner(
        &self,
        doc: &mut Doc,
        name: &str,
        n: &spacy_syntax::EntityRecognizer,
    ) -> Result<()> {
        let Some(model) = &n.model else {
            return Err(Error::Component(format!("ner '{name}' has no model")));
        };
        let tokvecs = self.transition_tokvecs(doc, name, model, false)?;
        let lower = lower_affine(model)?;
        let maxout = model.n_p >= 2;
        let relu = model.n_p < 2 && model.upper_w.is_none();
        n.recognize_with_scores(doc, |live: &[&spacy_syntax::State]| {
            let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
            let mut ids = vec![0i32; model.n_f];
            for st in live {
                st.set_context_tokens(&mut ids);
                state_ids.push(ids.iter().map(|&v| v as i64).collect());
            }
            let hiddens = lower.hidden_for_states(&tokvecs, &state_ids, maxout, relu)?;
            model.scores_from_hiddens(&hiddens)
        })
        .map_err(Error::Syntax)
    }

    /// Token encodings for a transition model: the listener path reuses the
    /// shared upstream tensor (parser in sm); the embedded path runs the
    /// blob's own tok2vec chain over doc feature ids (ner in sm).
    fn transition_tokvecs(
        &self,
        doc: &Doc,
        name: &str,
        model: &spacy_syntax::ParserModel,
        use_listener: bool,
    ) -> Result<ndarray::Array2<f32>> {
        if use_listener {
            // the blob's tok2vec is a Tok2VecListener passthrough; feed the
            // shared tensor through it
            let shared = self.pipeline.iter().find_map(|c| match c {
                Component::Tok2Vec(t) => t.last_tensor(),
                _ => None,
            });
            let tensor = shared.ok_or_else(|| {
                Error::Component(format!(
                    "parser '{name}' expects a tok2vec upstream listener tensor"
                ))
            })?;
            model
                // faithful shape: thinc's list2array takes a LIST of per-doc
                // tensors; batch of one
                .tokvecs(&spacy_nn::Input::List2(vec![tensor]))
                .map_err(Error::Syntax)
        } else {
            let columns = nn_seam::feature_columns(model.tok2vec.as_deref().ok_or_else(
                || Error::Component(format!("ner '{name}' has no tok2vec layer")),
            )?)
            .ok_or_else(|| {
                Error::Component(format!("ner '{name}' graph has no FeatureExtractor"))
            })?;
            let input = spacy_nn::Input::ListInts2(vec![nn_seam::feature_ids(doc, &columns)?]);
            model.tokvecs(&input).map_err(Error::Syntax)
        }
    }
}

/// Reconstruct the `PrecomputableAffine` from a ParserModel's deserialized
/// parts (same C-order layouts: w (nF*nO*nP, nI), b (nO*nP), pad (nF*nO*nP)).
fn lower_affine(model: &spacy_syntax::ParserModel) -> Result<spacy_nn::precompute::PrecomputableAffine> {
    let w = model
        .lower_w
        .as_ref()
        .ok_or_else(|| Error::Component("transition model missing lower W".into()))?
        .clone();
    let b = model
        .lower_b
        .as_ref()
        .ok_or_else(|| Error::Component("transition model missing lower bias".into()))?
        .iter()
        .copied()
        .collect();
    let pad = model
        .lower_pad
        .as_ref()
        .ok_or_else(|| Error::Component("transition model missing lower pad".into()))?
        .iter()
        .copied()
        .collect();
    let n_i = w.ncols();
    Ok(spacy_nn::precompute::PrecomputableAffine {
        w,
        b,
        pad,
        n_f: model.n_f,
        n_o: model.n_o,
        n_p: model.n_p,
        n_i,
    })
}

/// Small helper used above to turn empty strings into errors.
trait NonEmptyOr {
    fn non_empty_or(self, err: impl FnOnce() -> Error) -> Result<String>;
}

impl NonEmptyOr for String {
    fn non_empty_or(self, err: impl FnOnce() -> Error) -> Result<String> {
        if self.is_empty() {
            Err(err())
        } else {
            Ok(self)
        }
    }
}
