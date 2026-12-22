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
//! - [`attributeruler`], [`entityruler`], [`entity_linker`], [`lemmatizer`],
//!   [`morphologizer`], [`senter`], [`tok2vec`]: pipeline components owned
//!   here
//! - [`morph`]: UFEATS canonicalization (morphology.pyx string functions)
//! - [`nn_seam`]: scoring seam for components owned here (spacy-nn pending)

pub mod attributeruler;
pub mod edit_tree;
pub mod entity_linker;
pub mod entityruler;
pub mod config;
pub mod lemmatizer;
pub mod lookups;
pub mod morph;
pub mod morphologizer;
pub mod msgpack;
pub mod nn_seam;
pub mod package;
pub mod senter;
pub mod scorer;
pub mod spancat;
pub mod spanruler;
pub mod textcat;
pub mod tok2vec;
pub mod tokenizer_state;
pub mod transformer;
pub mod util;

use spacy_core::{Doc, Vocab};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// Flat error type. Hand-rolled on purpose: no anyhow/thiserror, no error
/// trees — new failure modes become new variants here.
#[derive(Debug)]
pub enum Error {
    Nn(spacy_nn::Error),
    Syntax(spacy_syntax::Error),
    Tokenizer(spacy_tokenizer::Error),
    Matcher(spacy_matcher::Error),
    Vectors(spacy_vectors::Error),
    Io(std::io::Error),
    Json(serde_json::Error),
    Trf(spacy_trf::Error),
    Pymorphy(spacy_pymorphy::Error),
    El(spacy_el::Error),
    BadConfig(String),
    BadModel(String),
    Unsupported(String),
    /// Runtime failure inside a pipeline component (attribute ruler index
    /// errors, malformed morph strings, empty candidate lists, ...).
    Component(String),
    /// spaCy Errors.E001: `nlp.disable_pipe`/`enable_pipe`/`remove_pipe`
    /// with a name that is not in the pipeline.
    PipeNotFound {
        name: String,
        available: Vec<String>,
    },
    /// spaCy Errors.E991: `select_pipes` with neither `disable` nor `enable`.
    SelectPipesNoArgs,
    /// spaCy Errors.E992: `select_pipes(enable=..., disable=...)` with
    /// inconsistent lists.
    SelectPipesConflict {
        enable: Vec<String>,
        disable: Vec<String>,
        names: Vec<String>,
    },
    /// Scoring failure inside Language.evaluate (tokenization mismatch
    /// against the gold docs, malformed gold annotation, ...).
    Score(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Nn(e) => write!(f, "nn error: {e}"),
            Error::Syntax(e) => write!(f, "syntax error: {e}"),
            Error::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Error::Matcher(e) => write!(f, "matcher error: {e}"),
            Error::Vectors(e) => write!(f, "vectors error: {e}"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::Trf(e) => write!(f, "trf error: {e}"),
            Error::Pymorphy(e) => write!(f, "pymorphy error: {e}"),
            Error::El(e) => write!(f, "el error: {e}"),
            Error::BadConfig(why) => write!(f, "bad config: {why}"),
            Error::BadModel(why) => write!(f, "bad model package: {why}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Component(why) => write!(f, "component error: {why}"),
            Error::PipeNotFound { name, available } => write!(
                f,
                "[E001] No component '{name}' found in pipeline. Available names: {available:?}"
            ),
            Error::SelectPipesNoArgs => write!(
                f,
                "[E991] The function `nlp.select_pipes` should be called with either a \
                 `disable` argument to list the names of the pipe components that should \
                 be disabled, or with an 'enable' argument that specifies which pipes \
                 should not be disabled."
            ),
            Error::SelectPipesConflict {
                enable,
                disable,
                names,
            } => write!(
                f,
                "[E992] The function `select_pipes` was called with `enable`={enable:?} \
                 and `disable`={disable:?} but that information is conflicting for the \
                 `nlp` pipeline with components {names:?}"
            ),
            Error::Score(why) => write!(f, "scoring error: {why}"),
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

impl From<spacy_matcher::Error> for Error {
    fn from(e: spacy_matcher::Error) -> Self {
        Error::Matcher(e)
    }
}

impl From<spacy_vectors::Error> for Error {
    fn from(e: spacy_vectors::Error) -> Self {
        Error::Vectors(e)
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

impl From<spacy_trf::Error> for Error {
    fn from(e: spacy_trf::Error) -> Self {
        Error::Trf(e)
    }
}

impl From<spacy_pymorphy::Error> for Error {
    fn from(e: spacy_pymorphy::Error) -> Self {
        Error::Pymorphy(e)
    }
}

impl From<spacy_el::Error> for Error {
    fn from(e: spacy_el::Error) -> Self {
        Error::El(e)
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
    /// Transformer encoding component (factory "curated_transformer",
    /// trf packages): produces the pooled token vectors the downstream
    /// listener models consume.
    Transformer(transformer::Transformer),
    AttributeRuler(attributeruler::AttributeRuler),
    /// EntityRuler — factory "entity_ruler" (patterns-based doc.ents).
    EntityRuler(entityruler::EntityRuler),
    /// EntityLinker — factory "entity_linker" (KB entity linking:
    /// doc.ents → token.ent_kb_id; candidates via the spacy-el
    /// CandidateSource trait, bundled KB by default).
    EntityLinker(entity_linker::EntityLinker),
    Lemmatizer(lemmatizer::Lemmatizer),
    /// EditTreeLemmatizer — factory "trainable_lemmatizer" (and factory
    /// "lemmatizer" with mode="edit_tree"): model-predicted edit trees.
    EditTreeLemmatizer(edit_tree::EditTreeLemmatizer),
    Morphologizer(morphologizer::Morphologizer),
    /// SentenceRecognizer — disabled in en_core_web_sm; wired for other
    /// packages.
    Senter(senter::Senter),
    /// SpanCategorizer — factories "spancat" / "spancat_singlelabel"
    /// (doc.spans[key] = scored span candidates).
    SpanCat(spancat::SpanCategorizer),
    /// SpanFinder — factory "span_finder" (per-token start/end scores).
    SpanFinder(spancat::SpanFinder),
    /// SpanRuler — factory "span_ruler" (matcher/phrase patterns to
    /// doc.spans[key], optional doc.ents).
    SpanRuler(spanruler::SpanRuler),
    /// TextCategorizer — factories "textcat" / "textcat_multilabel"
    /// (doc.cats = label -> score).
    TextCat(textcat::TextCategorizer),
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
            Component::Transformer(t) => &t.name,
            Component::AttributeRuler(a) => &a.name,
            Component::EntityRuler(e) => &e.name,
            Component::EntityLinker(e) => &e.name,
            Component::Lemmatizer(l) => &l.name,
            Component::EditTreeLemmatizer(l) => &l.name,
            Component::Morphologizer(m) => &m.name,
            Component::Senter(s) => &s.name,
            Component::SpanCat(s) => &s.name,
            Component::SpanFinder(s) => &s.name,
            Component::SpanRuler(s) => &s.name,
            Component::TextCat(t) => &t.name,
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
            Component::Transformer(t) => t.process(doc),
            Component::AttributeRuler(a) => a.process(doc),
            Component::EntityRuler(e) => e.process(doc),
            Component::Lemmatizer(l) => l.process(doc),
            Component::EditTreeLemmatizer(l) => l.process(doc),
            Component::Morphologizer(m) => m.process(doc),
            Component::Senter(s) => s.process(doc),
            Component::SpanCat(s) => s.process(doc),
            Component::SpanFinder(s) => s.process(doc),
            Component::SpanRuler(s) => s.process(doc),
            Component::TextCat(t) => t.process(doc),
            // EntityLinker is self-contained (embedded tok2vec blob; reads
            // doc.ents/doc.sents set by earlier components).
            Component::EntityLinker(e) => e.process(doc),
        }
    }
}

/// Port of `spacy.language.Language` (inference parts).
pub struct Language {
    pub vocab: Arc<Vocab>,
    pub tokenizer: spacy_tokenizer::Tokenizer,
    /// ALL constructed components in config [nlp] pipeline order (Python
    /// `self._components`; disabled components are constructed too — they
    /// are only skipped at run time). tok2vec runs first as the shared
    /// upstream.
    pub pipeline: Vec<Component>,
    /// All component names in pipeline order (Python `component_names`).
    pub pipeline_names: Vec<String>,
    pub meta: serde_json::Value,
    /// Names of disabled components (Python `self._disabled`, an
    /// insertion-ordered list; runtime-mutable via
    /// disable_pipe/enable_pipe/select_pipes). The run loop skips these.
    pub disabled: Vec<String>,
    /// Default batch size for `pipe`/`pipe_batch`/`evaluate`
    /// (`nlp.batch_size`; config [nlp] batch_size, Language default 1000).
    pub batch_size: usize,
    /// The parsed package config.
    pub config: Config,
    /// Upstream tok2vec layers by component name (tok2vec sharing with
    /// tagger/parser listeners; see package::build_components).
    pub upstreams: std::collections::HashMap<String, Arc<spacy_nn::Layer>>,
    /// Parser/ner beam settings by component name
    /// (`Parser` cfg beam_width/beam_density/beam_update_prob; width <= 1
    /// routes to the greedy path — the v3 packages carry no beam keys, so
    /// defaults apply).
    pub beam_cfgs: std::collections::HashMap<String, package::BeamCfg>,
    /// Custom-code tokenizer routing ([`TokRoute`]; zh only among the
    /// released packages).
    pub tok_route: TokRoute,
}

/// `Defaults.create_tokenizer` routing (spacy/lang/<lang>/__init__.py):
/// every released package uses the composed-regex `Tokenizer` except zh,
/// whose Defaults carry the custom `ChineseTokenizer` (segmenter="char" —
/// the jieba/pkuseg segmenters need optional third-party deps and stay out
/// of scope, mirroring the ja/ko exclusions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokRoute {
    /// Standard rules tokenizer (serialized `tokenizer` file or language
    /// rules).
    Standard,
    /// `ChineseTokenizer.__call__` with `segmenter == "char"`: split the
    /// text into characters and rebuild via `util.get_words_and_spaces`.
    ZhChar,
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
        // nlp.batch_size: the [nlp] key when present, else the Language
        // default (spacy/language.py `batch_size: int = 1000`).
        let batch_size = config.get_int_or("nlp", "batch_size", 1000).max(1) as usize;

        // Vocab: strings.json -> store; vectors dir -> Vectors table
        // (Vocab.from_disk order: strings -> vectors -> lookups; the
        // [nlp] `spacy.Vectors.v1` factory creates the table even for
        // packages whose vocab/vectors is the empty (0,0) npy, so it is
        // always constructed here — vectors_length stays 0 for sm).
        let mut vocab = Vocab::new();
        let mut strings_bytes: Option<Vec<u8>> = None;
        if let Some(strings_path) = &layout.strings_json {
            let bytes = std::fs::read(strings_path)?;
            let strings =
                spacy_strings::StringStore::from_strings_json(&bytes).map_err(Error::Json)?;
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            strings_mut.strings = strings;
            strings_bytes = Some(bytes);
        }
        if let Some(vocab_dir) = &layout.vocab_dir {
            let mut vectors = spacy_vectors::Vectors::new((0, 0));
            vectors.from_disk(vocab_dir, &["strings"])?;
            // `Vectors.strings`: in Python this aliases vocab.strings
            // (`self._vectors.strings = self.strings`) and floret-mode
            // StaticVectors resolves key ids to strings through it. Rust
            // StringStore cannot be shared by reference, so the table
            // carries its own store built from the same strings.json;
            // `Language::pipe` re-interns each doc's token strings into it
            // (StringStore::add is idempotent). Inert for default-mode
            // tables (find/key2row never consult the store).
            if let Some(bytes) = &strings_bytes {
                let store =
                    spacy_strings::StringStore::from_strings_json(bytes).map_err(Error::Json)?;
                vectors.strings = Some(Arc::new(store));
            }
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            strings_mut.set_vectors(Some(Arc::new(vectors)));
        }
        if let Some(lookups_path) = &layout.vocab_lookups_bin {
            let bytes = std::fs::read(lookups_path)?;
            let value = msgpack::decode(&bytes)?;
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            lookups::load_vocab_lookups(&value, &mut strings_mut.lookups)?;
        }
        {
            let strings_mut = Arc::get_mut(&mut vocab).expect("vocab not yet shared");
            strings_mut.lang = lang.clone();
        }

        // Tokenizer: language defaults first (the `lang/<lang>` rules the
        // package's [nlp] language selects — Defaults.create_tokenizer),
        // then the `tokenizer` file state overrides regexes + exceptions
        // (tokenizer.pyx from_disk). The tokenizer crate's `from_serialized`
        // produces exactly that final state; packages without the file fall
        // back to the language's embedded rules (en for unknown codes,
        // matching the historical fallback).
        let tokenizer = match &layout.tokenizer_file {
            Some(p) => {
                let bytes = std::fs::read(p)?;
                spacy_tokenizer::Tokenizer::from_serialized(&vocab, &bytes)?
            }
            None => {
                let rules = spacy_tokenizer::lang::try_rules(&lang)
                    .unwrap_or_else(|_| spacy_tokenizer::en::rules());
                spacy_tokenizer::Tokenizer::new(vocab.clone(), rules)
            }
        };
        // zh packages ship a tokenizer/ DIRECTORY (segmenter cfg + pkuseg
        // payload) and no serialized `tokenizer` file: Python routes Doc
        // building through ChineseTokenizer regardless of the file state.
        let tok_route = if lang == "zh" {
            TokRoute::ZhChar
        } else {
            TokRoute::Standard
        };

        // Components in config order — ALL of them, including the disabled
        // ones (spaCy constructs disabled pipes at load; they are only
        // skipped at run time, so a later `enable_pipe` can run them).
        // tok2vec runs first as the upstream.
        let (pipeline, upstreams, beam_cfgs) =
            package::build_components(&layout, &config, &pipeline_names_all, &vocab, &tokenizer)?;

        Ok(Language {
            vocab,
            tokenizer,
            pipeline,
            pipeline_names: pipeline_names_all,
            meta,
            disabled,
            batch_size,
            config,
            upstreams,
            beam_cfgs,
            tok_route,
        })
    }

    /// Tokenize + run the pipeline over one text (Language.__call__).
    /// Delegates to [`Language::pipe_batch`] with a one-doc batch — the
    /// batch machinery reduces to the per-doc seams there (see the
    /// batch-exactness fixture; batched and per-doc forwards agree to the
    /// float because every op in the graphs is row-independent).
    ///
    /// Component wiring (en_core_web_sm shape and beyond):
    /// - tok2vec runs first and encodes the doc once; the tensor (doc.tensor
    ///   equivalent) feeds Tok2VecListener-based models downstream: tagger,
    ///   parser, morphologizer and trainable lemmatizer in the de-style
    ///   packages (models whose graph carries a Tok2VecListener node instead
    ///   of an embedded FeatureExtractor).
    /// - Tagger: listener model — scores = softmax over the shared tensor
    ///   (an embedded-tok2vec tagger would route through feature ids).
    /// - Parser: listener model — tokvecs feed the PrecomputableAffine state
    ///   scorer, driven through `parse_greedy_with_scores`; packages without
    ///   a shared tok2vec (mk-style) embed their own and route through
    ///   feature ids automatically.
    /// - Ner: EMBEDDED tok2vec chain inside its own blob — feature ids are
    ///   built from the doc (`nn_seam::feature_ids`) and run through
    ///   `ParserModel::tokvecs`.
    /// - Senter / Morphologizer / EditTreeLemmatizer: embedded tok2vec models
    ///   run `Pipe::process`; listener models score over the shared tensor.
    /// - AttributeRuler / rule Lemmatizer: `Pipe::process`.
    pub fn pipe(&self, text: &str) -> Result<Doc> {
        let mut docs = self.pipe_batch(std::slice::from_ref(&text), Some(self.batch_size))?;
        Ok(docs.remove(0))
    }

    /// Batched pipeline — port of `Language.pipe`: process `texts`
    /// batch-by-batch in pipeline order. spaCy runs each component over the
    /// whole stream, batch-by-batch (`util.minibatch` over
    /// `nlp.batch_size`), before the next component starts; the same
    /// component-major order runs here, with the per-component batch
    /// forwards parallelized across chunks with rayon (spaCy's n_process
    /// fork model is replaced by threads; chunks write disjoint doc ranges
    /// and are collected in order, and every tensor op is row-independent
    /// across docs — see the batch-exactness fixture — so ordering and
    /// output equal sequential processing).
    ///
    /// Batching details per component (this is where batching buys speed —
    /// the tok2vec forward runs once per BATCH over all its docs):
    /// - tok2vec: one `List[Ints2d]` forward for the batch
    ///   (`nn_seam::encode_docs_batch`; thinc's with_array inserts
    ///   inter-doc pad rows, keeping window boundaries per doc).
    /// - transformer: spacy-trf's `TransformerPipe` API is per-doc, so the
    ///   trf path encodes per doc within the batch (its piece encoding +
    ///   forward batch over the doc's pieces internally).
    /// - tagger listener: one forward over the batch tensors
    ///   (`List[Floats2d]` -> with_array(softmax) -> per-doc matrices).
    /// - parser/ner: the tokvecs forward is batched through the transition
    ///   model's own tok2vec chain; the state machine then parses each doc
    ///   against its own tokvecs slice.
    /// - listeners whose upstream did not run (runtime-disabled tok2vec):
    ///   score over an all-zeros (n_tokens, width) tensor, mirroring
    ///   Tok2VecListener.forward's zero-filled fallback for empty
    ///   doc.tensor (spacy/ml/models/tok2vec.py; width = the graph's
    ///   terminal dense-layer input dim).
    pub fn pipe_batch(&self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Doc>> {
        let bs = batch_size.unwrap_or(self.batch_size).max(1);
        // make_doc for every text (zh routes through the char segmenter).
        let mut docs: Vec<Doc> = texts
            .iter()
            .map(|text| -> Result<Doc> {
                match self.tok_route {
                    TokRoute::ZhChar => {
                        Ok(spacy_tokenizer::lang::zh::tokenize(&self.vocab, text)?)
                    }
                    TokRoute::Standard => Ok(self.tokenizer.tokenize(text)),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        // Floret StaticVectors lookups resolve ORTH ids to strings through
        // the vectors table's own store (a load-time copy of vocab.strings
        // — see load_model_dir; Python shares one store). Intern each doc's
        // token strings into it so runtime (OOV) tokens resolve; add() is
        // idempotent and only floret tables consult the store.
        if let Some(vectors) = &self.vocab.vectors {
            if vectors.mode == spacy_vectors::Mode::Floret {
                if let Some(store) = &vectors.strings {
                    for doc in &mut docs {
                        for i in 0..doc.len() {
                            store.add(doc.word(i));
                        }
                    }
                }
            }
        }
        // Per-doc shared upstream tensors (the doc.tensor equivalent that
        // listener models consume), filled by the tok2vec/transformer pass.
        let mut shared: Vec<Option<ndarray::Array2<f32>>> =
            (0..docs.len()).map(|_| None).collect();
        for (name, comp) in self.active_pipeline() {
            match comp {
                Component::Tok2Vec(t) => {
                    let model = t.model.clone();
                    run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                        let refs: Vec<&Doc> = batch.iter().collect();
                        let tensors = nn_seam::encode_docs_batch(&model, &refs)?;
                        for (slot, tensor) in sh.iter_mut().zip(tensors) {
                            *slot = Some(tensor);
                        }
                        Ok::<Vec<()>, Error>(vec![])
                    })?;
                    // keep the single-doc seam in step (last processed tensor)
                    if let Some(last) = shared.last().cloned() {
                        *t.cache.lock().map_err(|_| {
                            Error::Component("tok2vec cache poisoned".into())
                        })? = last;
                    }
                }
                Component::Transformer(t) => {
                    // trf packages: the transformer runs first; its pooled
                    // per-token vectors feed the LastTransformerLayerListener
                    // models downstream through the same seam as tok2vec.
                    let model = t.model.clone();
                    run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                        for (doc, slot) in batch.iter_mut().zip(sh.iter_mut()) {
                            // per-doc forward (spacy-trf API is per-doc)
                            let inputs = transformer::token_inputs(doc);
                            let out = model.process(&inputs).map_err(Error::Trf)?;
                            *slot = Some(out.token_vectors);
                        }
                        Ok::<Vec<()>, Error>(vec![])
                    })?;
                    if let Some(last) = shared.last().cloned() {
                        *t.cache.lock().map_err(|_| {
                            Error::Component("transformer cache poisoned".into())
                        })? = last;
                    }
                }
                Component::Tagger(t) => {
                    let embedded = t
                        .model
                        .as_deref()
                        .map(|m| nn_seam::feature_columns(m).is_some())
                        .unwrap_or(false);
                    let layer = t.model.as_deref().ok_or_else(|| {
                        Error::Component(format!("tagger '{name}' has no model"))
                    })?;
                    if embedded {
                        // embedded tok2vec tagger: run the graph over feature
                        // ids (no released v3 package ships this shape, but
                        // the seam keeps Component::Tagger self-contained)
                        run_batches(&mut docs, &mut shared, bs, |batch, _| {
                            for doc in batch.iter_mut() {
                                let columns = nn_seam::columns_for(layer).map_err(|_| {
                                    Error::Component(format!(
                                        "tagger '{name}' graph has no FeatureExtractor"
                                    ))
                                })?;
                                let input = spacy_nn::Input::ListInts2(vec![
                                    nn_seam::feature_ids(doc, &columns)?,
                                ]);
                                let scores = nn_seam::single_doc_scores(layer.forward(&input)?)?;
                                t.tag_with_scores(doc, &scores)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    } else {
                        // listener: one forward over the whole batch, then
                        // tag each doc with its score matrix
                        run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                            let tensors = batch_tensors(batch, sh, layer, name)?;
                            let lengths: Vec<usize> =
                                batch.iter().map(|d| d.len()).collect();
                            let scores_list = nn_seam::batch_scores(
                                layer.forward(&spacy_nn::Input::List2(tensors))?,
                                &lengths,
                            )?;
                            for (doc, scores) in batch.iter_mut().zip(&scores_list) {
                                t.tag_with_scores(doc, scores)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    }
                }
                Component::Morphologizer(m) => {
                    if m.is_listener() {
                        let model = m.model.clone();
                        run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                            for (doc, slot) in batch.iter_mut().zip(sh.iter()) {
                                let tokvecs = listener_tensor(
                                    slot,
                                    doc.len(),
                                    &model,
                                    name,
                                )?;
                                let scores = m.scores_from_tensor(&tokvecs)?;
                                m.process_with_scores(doc, &scores)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    } else {
                        run_batches(&mut docs, &mut shared, bs, |batch, _| {
                            for doc in batch.iter_mut() {
                                m.process(doc)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    }
                }
                Component::EditTreeLemmatizer(l) => {
                    if l.is_listener() {
                        let model = l.model.clone();
                        run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                            for (doc, slot) in batch.iter_mut().zip(sh.iter()) {
                                let tokvecs = listener_tensor(slot, doc.len(), &model, name)?;
                                let guesses = l.guesses_from_tensor(doc, &tokvecs)?;
                                l.set_annotations(doc, &guesses)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    } else {
                        run_batches(&mut docs, &mut shared, bs, |batch, _| {
                            for doc in batch.iter_mut() {
                                l.process(doc)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    }
                }
                Component::Senter(s) => {
                    if s.is_listener() {
                        let model = s.model.clone();
                        run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                            for (doc, slot) in batch.iter_mut().zip(sh.iter()) {
                                let tokvecs = listener_tensor(slot, doc.len(), &model, name)?;
                                s.process_with_tensor(doc, &tokvecs)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    } else {
                        run_batches(&mut docs, &mut shared, bs, |batch, _| {
                            for doc in batch.iter_mut() {
                                s.process(doc)?;
                            }
                            Ok::<Vec<()>, Error>(vec![])
                        })?;
                    }
                }
                Component::Parser(p) => {
                    // beam cfg hoisted so the parallel closure captures no
                    // &self (Language is !Sync through the matcher-backed
                    // Component variants)
                    let beam = self.beam_cfgs.get(name).copied().unwrap_or_default();
                    run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                        let model = p.model.as_ref().ok_or_else(|| {
                            Error::Component(format!("parser '{name}' has no model"))
                        })?;
                        let tokvecs = batch_transition_tokvecs(name, model, batch, sh)?;
                        // the batched tokvecs forward is one gemm (no doc
                        // parallelism inside), so the per-doc STATE MACHINES
                        // parallelize within the batch (docs are
                        // independent; rayon nests fine over the batch loop)
                        batch
                            .par_iter_mut()
                            .zip(&tokvecs)
                            .map(|(doc, tv)| {
                                if beam.width > 1 {
                                    // the winning beam score is dropped:
                                    // parity output carries annotations,
                                    // not internals
                                    let _score =
                                        run_parser_beam(doc, name, p, model, tv, beam)?;
                                } else {
                                    run_parser(doc, name, p, model, tv)?;
                                }
                                Ok(())
                            })
                            .collect::<Result<Vec<()>>>()?;
                        Ok::<Vec<()>, Error>(vec![])
                    })?;
                }
                Component::Ner(n) => {
                    let beam = self.beam_cfgs.get(name).copied().unwrap_or_default();
                    run_batches(&mut docs, &mut shared, bs, |batch, sh| {
                        let model = n.model.as_ref().ok_or_else(|| {
                            Error::Component(format!("ner '{name}' has no model"))
                        })?;
                        let tokvecs = batch_transition_tokvecs(name, model, batch, sh)?;
                        // per-doc state machines in parallel (see the
                        // parser arm note)
                        batch
                            .par_iter_mut()
                            .zip(&tokvecs)
                            .map(|(doc, tv)| {
                                if beam.width > 1 {
                                    let _score =
                                        run_ner_beam(doc, name, n, model, tv, beam)?;
                                } else {
                                    run_ner(doc, name, n, model, tv)?;
                                }
                                Ok(())
                            })
                            .collect::<Result<Vec<()>>>()?;
                        Ok::<Vec<()>, Error>(vec![])
                    })?;
                }
                other => {
                    // rule components (attribute_ruler, entity_ruler,
                    // lemmatizer, spanruler, textcat, ...): per-doc, no NN
                    // forward to batch — run sequentially over all docs
                    // (matcher callbacks keep Component !Sync, so these are
                    // not pushed through the rayon batch helper)
                    for doc in docs.iter_mut() {
                        other.process(doc)?;
                    }
                }
            }
        }
        Ok(docs)
    }

    /// Token encodings for a transition model, routed by the blob's own
    /// tok2vec graph shape: a listener graph (Tok2VecListener passthrough, no
    /// FeatureExtractor — the parser in sm/de) reuses the shared upstream
    /// tensor; an embedded graph (the ner in sm, and ALL transition
    /// components in mk-style packages that ship no shared tok2vec) runs the
    /// blob's own chain over doc feature ids.
    ///
    /// Single-doc convenience seam reading the upstream cache — the batched
    /// path (`pipe_batch`) computes tokvecs per batch instead via
    /// [`batch_transition_tokvecs`].
    pub fn transition_tokvecs(
        &self,
        doc: &Doc,
        name: &str,
        model: &spacy_syntax::ParserModel,
    ) -> Result<ndarray::Array2<f32>> {
        let embedded = model
            .tok2vec
            .as_deref()
            .map(|tv| nn_seam::feature_columns(tv).is_some())
            .unwrap_or(false);
        if !embedded {
            // listener: feed the shared tensor through the blob's graph
            let shared = self.pipeline.iter().find_map(|c| match c {
                Component::Tok2Vec(t) => t.last_tensor(),
                Component::Transformer(t) => t.last_tensor(),
                _ => None,
            });
            let tensor = shared.ok_or_else(|| {
                Error::Component(format!(
                    "component '{name}' expects a tok2vec upstream listener tensor"
                ))
            })?;
            model
                // faithful shape: thinc's list2array takes a LIST of per-doc
                // tensors; batch of one
                .tokvecs(&spacy_nn::Input::List2(vec![tensor]))
                .map_err(Error::Syntax)
        } else {
            let tok2vec = model.tok2vec.as_deref().ok_or_else(|| {
                Error::Component(format!("component '{name}' has no tok2vec layer"))
            })?;
            // columns_for appends ORTH when the embedded graph carries a
            // StaticVectors node (md's ner embeds one)
            let columns = nn_seam::columns_for(tok2vec).map_err(|_| {
                Error::Component(format!("component '{name}' graph has no FeatureExtractor"))
            })?;
            let input = spacy_nn::Input::ListInts2(vec![nn_seam::feature_ids(doc, &columns)?]);
            model.tokvecs(&input).map_err(Error::Syntax)
        }
    }

    /// The ACTIVE (non-disabled) components in run order — Python
    /// `nlp.pipeline`. Disabled components stay constructed (see
    /// [`Language::pipeline`]); the run loop skips them.
    pub fn active_pipeline(&self) -> Vec<(&str, &Component)> {
        self.pipeline_names
            .iter()
            .zip(&self.pipeline)
            .filter(|(name, _)| !self.disabled.contains(name))
            .map(|(name, comp)| (name.as_str(), comp))
            .collect()
    }

    /// Python `nlp.pipe_names`: names of the active components.
    pub fn pipe_names(&self) -> Vec<String> {
        self.active_pipeline()
            .into_iter()
            .map(|(name, _)| name.to_string())
            .collect()
    }

    /// Python `nlp.disable_pipe` (Errors.E001 on unknown names): the
    /// component stays constructed but the run loop skips it, leaving its
    /// annotations unset. Downstream listeners whose upstream was disabled
    /// score over a zero tensor (see `pipe_batch`) — exactly spaCy's
    /// Tok2VecListener fallback. No-op when already disabled.
    pub fn disable_pipe(&mut self, name: &str) -> Result<()> {
        self.require_pipe(name)?;
        if !self.disabled.iter().any(|n| n == name) {
            self.disabled.push(name.to_string());
        }
        Ok(())
    }

    /// Python `nlp.enable_pipe`: re-run a previously disabled component
    /// (E001 on unknown names; no-op when already enabled).
    pub fn enable_pipe(&mut self, name: &str) -> Result<()> {
        self.require_pipe(name)?;
        self.disabled.retain(|n| n != name);
        Ok(())
    }

    /// Python `nlp.select_pipes`: disable a set of pipes, restoring exactly
    /// the pipes disabled by this call when the returned [`DisabledPipes`]
    /// guard drops (the Rust stand-in for the `with nlp.select_pipes(...)`
    /// context manager). Errors: E991 when both arguments are missing, E992
    /// when `enable` and `disable` conflict, E001 on unknown names (via the
    /// membership check against `component_names`).
    pub fn select_pipes<'a>(
        &'a mut self,
        disable: Option<&[&str]>,
        enable: Option<&[&str]>,
    ) -> Result<DisabledPipes<'a>> {
        if disable.is_none() && enable.is_none() {
            return Err(Error::SelectPipesNoArgs);
        }
        let disable: Vec<String> = if let Some(enable) = enable {
            let enable: Vec<String> = enable.iter().map(|s| s.to_string()).collect();
            // to_disable = every pipe not in enable (pipe_names order)
            let to_disable: Vec<String> = self
                .pipeline_names
                .iter()
                .filter(|n| !enable.contains(n))
                .cloned()
                .collect();
            if let Some(disable) = disable {
                let disable: Vec<String> = disable.iter().map(|s| s.to_string()).collect();
                if disable != to_disable {
                    return Err(Error::SelectPipesConflict {
                        enable,
                        disable,
                        names: self.pipeline_names.clone(),
                    });
                }
            }
            for name in &to_disable {
                self.require_pipe(name)?;
            }
            to_disable
        } else {
            let disable: Vec<String> =
                disable.unwrap_or(&[]).iter().map(|s| s.to_string()).collect();
            for name in &disable {
                self.require_pipe(name)?;
            }
            disable
        };
        // DisabledPipes restores only the pipes disabled HERE; pipes that
        // were already disabled stay disabled after the guard drops.
        let to_restore: Vec<String> = disable
            .into_iter()
            .filter(|d| !self.disabled.contains(d))
            .collect();
        for name in &to_restore {
            self.disabled.push(name.clone());
        }
        Ok(DisabledPipes {
            nlp: self,
            to_restore,
        })
    }

    fn require_pipe(&self, name: &str) -> Result<()> {
        if self.pipeline_names.iter().any(|n| n == name) {
            Ok(())
        } else {
            Err(Error::PipeNotFound {
                name: name.to_string(),
                available: self.pipeline_names.clone(),
            })
        }
    }

    /// Port of `Language.evaluate` (inference side): run the pipeline over
    /// the gold docs' texts and score the predicted docs against the gold
    /// annotations (`Scorer.score` over the components that carry a Python
    /// `score`: tokenizer tokenization PRF, tag/pos/morph/lemma accuracy,
    /// sentence PRF, dependency UAS/LAS, entity PRF — see [`scorer`]).
    /// `speed` = words / seconds over the same window Python times
    /// (make_doc loop + pipe).
    ///
    /// Gold docs are DocBin (.spacy) docs. Scoring assumes the predicted
    /// tokenization matches the gold tokenization (identity Example
    /// alignment) — true for gold corpora built from the same model's
    /// parse, which is how spaCy's own evaluate flow is used here; docs
    /// whose tokenization differs yield `Error::Score`.
    pub fn evaluate(
        &self,
        gold_docs: &[spacy_core::Doc],
        batch_size: Option<usize>,
    ) -> Result<serde_json::Value> {
        let texts: Vec<&str> = gold_docs.iter().map(|d| d.text()).collect();
        // Python times the make_doc loop + pipe and reports words/second.
        let start = std::time::Instant::now();
        let predicted = self.pipe_batch(&texts, batch_size)?;
        let elapsed = start.elapsed().as_secs_f64();
        let examples: Vec<scorer::Example> = predicted
            .iter()
            .zip(gold_docs.iter())
            .map(|(p, g)| scorer::Example {
                predicted: p,
                reference: g,
            })
            .collect();
        let mut results = scorer::score_pipeline(self, &examples)?;
        let n_words: usize = predicted.iter().map(|d| d.len()).sum();
        let speed = if elapsed > 0.0 {
            n_words as f64 / elapsed
        } else {
            0.0
        };
        results.insert("speed".to_string(), serde_json::json!(speed));
        Ok(serde_json::Value::Object(results))
    }
}

/// Greedy arc-eager parse with precomputed tokvecs feeding the state
/// scorer (`parse_greedy_with_scores`; the cached-table path is the
/// batched equivalent of the same math in spacy-syntax's predict_scores).
/// Tokvecs come from the batched forward in `pipe_batch` (or
/// [`Language::transition_tokvecs`] for direct calls). Free functions (not
/// methods) so the rayon batch closures capture no `&Language` (Component
/// is !Sync through the matcher-backed variants).
fn run_parser(
    doc: &mut Doc,
    _name: &str,
    p: &spacy_syntax::TransitionParser,
    model: &spacy_syntax::ParserModel,
    tokvecs: &ndarray::Array2<f32>,
) -> Result<()> {
    let lower = lower_affine(model)?;
    let maxout = model.n_p >= 2;
    // ReLU only applies when nP < 2 and there is no upper layer
    // (spacy-nn PrecomputableAffine docs; sm parser: nP=2, upper Linear).
    let relu = model.n_p < 2 && model.upper_w.is_none();
    // Hoist the cached table out of the greedy loop: rebuilding it per
    // round is a (n_tokens, nI) x (nI, nF*nO*nP) GEMM + 16MB write per
    // round (thousands of rounds on long docs).
    let table = lower.precompute(tokvecs)?;
    p.parse_greedy_with_scores(doc, |live: &[&spacy_syntax::State]| {
        let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
        let mut ids = vec![0i32; model.n_f];
        for st in live {
            st.set_context_tokens(&mut ids);
            state_ids.push(ids.iter().map(|&v| v as i64).collect());
        }
        let hiddens = lower.hidden_for_states_with_table(&table, &state_ids, maxout, relu)?;
        model.scores_from_hiddens(&hiddens)
    })
    .map_err(Error::Syntax)
}

/// Beam decode with the tokvecs feeding the state scorer
/// (`Parser.beam_parse`; width/density from the component cfg — called
/// only for beam_width > 1, since `Parser.predict` routes width 1 to the
/// greedy path). Returns the winning beam score (`beam.score`); parity
/// output carries annotations, so the score is dropped.
fn run_parser_beam(
    doc: &mut Doc,
    _name: &str,
    p: &spacy_syntax::TransitionParser,
    model: &spacy_syntax::ParserModel,
    tokvecs: &ndarray::Array2<f32>,
    beam: package::BeamCfg,
) -> Result<f32> {
    let lower = lower_affine(model)?;
    let maxout = model.n_p >= 2;
    let relu = model.n_p < 2 && model.upper_w.is_none();
    let table = lower.precompute(tokvecs)?;
    p.parse_beam_with_scores(
        doc,
        beam.width,
        beam.density,
        beam.update_prob,
        |live: &[&spacy_syntax::State]| {
            let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
            let mut ids = vec![0i32; model.n_f];
            for st in live {
                st.set_context_tokens(&mut ids);
                state_ids.push(ids.iter().map(|&v| v as i64).collect());
            }
            let hiddens = lower.hidden_for_states_with_table(&table, &state_ids, maxout, relu)?;
            model.scores_from_hiddens(&hiddens)
        },
    )
    .map_err(Error::Syntax)
}

/// Greedy Bilu-Moore NER with the (batched) tokvecs feeding the state
/// scorer through the embedded tok2vec chain.
fn run_ner(
    doc: &mut Doc,
    _name: &str,
    n: &spacy_syntax::EntityRecognizer,
    model: &spacy_syntax::ParserModel,
    tokvecs: &ndarray::Array2<f32>,
) -> Result<()> {
    let lower = lower_affine(model)?;
    let maxout = model.n_p >= 2;
    let relu = model.n_p < 2 && model.upper_w.is_none();
    let table = lower.precompute(tokvecs)?;
    n.recognize_with_scores(doc, |live: &[&spacy_syntax::State]| {
        let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
        let mut ids = vec![0i32; model.n_f];
        for st in live {
            st.set_context_tokens(&mut ids);
            state_ids.push(ids.iter().map(|&v| v as i64).collect());
        }
        let hiddens = lower.hidden_for_states_with_table(&table, &state_ids, maxout, relu)?;
        model.scores_from_hiddens(&hiddens)
    })
    .map_err(Error::Syntax)
}

/// Beam NER with the embedded tok2vec chain (`Parser.beam_parse`
/// inherited by EntityRecognizer; beam_width > 1 only). Returns the
/// winning beam score, dropped like the parser's.
fn run_ner_beam(
    doc: &mut Doc,
    _name: &str,
    n: &spacy_syntax::EntityRecognizer,
    model: &spacy_syntax::ParserModel,
    tokvecs: &ndarray::Array2<f32>,
    beam: package::BeamCfg,
) -> Result<f32> {
    let lower = lower_affine(model)?;
    let maxout = model.n_p >= 2;
    let relu = model.n_p < 2 && model.upper_w.is_none();
    let table = lower.precompute(tokvecs)?;
    n.recognize_beam_with_scores(
        doc,
        beam.width,
        beam.density,
        beam.update_prob,
        |live: &[&spacy_syntax::State]| {
            let mut state_ids: Vec<Vec<i64>> = Vec::with_capacity(live.len());
            let mut ids = vec![0i32; model.n_f];
            for st in live {
                st.set_context_tokens(&mut ids);
                state_ids.push(ids.iter().map(|&v| v as i64).collect());
            }
            let hiddens = lower.hidden_for_states_with_table(&table, &state_ids, maxout, relu)?;
            model.scores_from_hiddens(&hiddens)
        },
    )
    .map_err(Error::Syntax)
}

/// Rust stand-in for spaCy's `DisabledPipes` context manager: restores the
/// pipes disabled by [`Language::select_pipes`] on drop (already-disabled
/// pipes excluded, so they stay disabled).
pub struct DisabledPipes<'a> {
    nlp: &'a mut Language,
    to_restore: Vec<String>,
}

impl Drop for DisabledPipes<'_> {
    fn drop(&mut self) {
        for name in &self.to_restore {
            self.nlp.disabled.retain(|n| n != name);
        }
    }
}

impl DisabledPipes<'_> {
    /// The pipes this guard will restore (Python `DisabledPipes.pipes`).
    pub fn pipes(&self) -> &[String] {
        &self.to_restore
    }

    /// Run the (guard-modified) pipeline — the with-block body stand-in:
    /// `let mut guard = nlp.select_pipes(..)?; let docs = guard.pipe_batch(..)?;`
    /// (the guard holds the `&mut Language`, like Python's `with nlp...`).
    pub fn pipe_batch(&mut self, texts: &[&str], batch_size: Option<usize>) -> Result<Vec<Doc>> {
        self.nlp.pipe_batch(texts, batch_size)
    }

    /// Single-text convenience (see [`DisabledPipes::pipe_batch`]).
    pub fn pipe(&mut self, text: &str) -> Result<Doc> {
        self.nlp.pipe(text)
    }

    /// The disabled set inside the guard (`nlp.disabled`).
    pub fn disabled(&self) -> &[String] {
        &self.nlp.disabled
    }

    /// The active component names inside the guard (`nlp.pipe_names`).
    pub fn pipe_names(&self) -> Vec<String> {
        self.nlp.pipe_names()
    }
}

/// Run `f` over `docs` in parallel chunks of `batch_size` (rayon
/// `par_chunks_mut`; spaCy's n_process fork model is replaced by threads).
/// Chunks run concurrently but write disjoint doc/shared ranges and are
/// collected in order; every tensor op is row-independent across docs, so
/// the result equals sequential processing (batch-exactness fixture).
fn run_batches<T, F>(
    docs: &mut [Doc],
    shared: &mut [Option<ndarray::Array2<f32>>],
    batch_size: usize,
    f: F,
) -> Result<Vec<Vec<T>>>
where
    F: Fn(&mut [Doc], &mut [Option<ndarray::Array2<f32>>]) -> Result<Vec<T>> + Sync,
    T: Send,
{
    debug_assert_eq!(docs.len(), shared.len());
    use rayon::prelude::*;
    docs.par_chunks_mut(batch_size)
        .zip(shared.par_chunks_mut(batch_size))
        .map(|(batch, sh)| f(batch, sh))
        .collect::<Result<Vec<_>>>()
}

/// The upstream tensor for one listener doc: the shared tensor when the
/// upstream ran, else an all-zeros (n_tokens, width) matrix —
/// Tok2VecListener.forward's fallback for an empty doc.tensor (upstream
/// disabled at runtime), with width = the graph's terminal dense input dim.
fn listener_tensor(
    shared: &Option<ndarray::Array2<f32>>,
    n_tokens: usize,
    model: &spacy_nn::Layer,
    name: &str,
) -> Result<ndarray::Array2<f32>> {
    match shared {
        Some(t) => Ok(t.clone()),
        None => {
            let width = nn_seam::listener_width(model).ok_or_else(|| {
                Error::Component(format!(
                    "component '{name}' expects a tok2vec upstream listener tensor"
                ))
            })?;
            Ok(ndarray::Array2::zeros((n_tokens, width)))
        }
    }
}

/// The listener tensors for a tagger batch (see `listener_tensor`).
fn batch_tensors(
    batch: &[Doc],
    shared: &[Option<ndarray::Array2<f32>>],
    model: &spacy_nn::Layer,
    name: &str,
) -> Result<Vec<ndarray::Array2<f32>>> {
    batch
        .iter()
        .zip(shared.iter())
        .map(|(doc, slot)| listener_tensor(slot, doc.len(), model, name))
        .collect()
}

/// Batched tokvecs for a transition model over one pipeline batch:
/// listener graphs receive the batch's shared tensors (zeros when the
/// upstream didn't run — see `pipe_batch`) through the blob's chain in one
/// `List[Floats2d]` forward; embedded graphs receive one feature-id matrix
/// per doc in a single `List[Ints2d]` forward. The concatenated output is
/// split back into per-doc (n_tokens, nI) slices (state feature ids are
/// doc-relative, so each doc parses against its own slice).
fn batch_transition_tokvecs(
    name: &str,
    model: &spacy_syntax::ParserModel,
    batch: &[Doc],
    shared: &[Option<ndarray::Array2<f32>>],
) -> Result<Vec<ndarray::Array2<f32>>> {
    let embedded = model
        .tok2vec
        .as_deref()
        .map(|tv| nn_seam::feature_columns(tv).is_some())
        .unwrap_or(false);
    let lengths: Vec<usize> = batch.iter().map(|d| d.len()).collect();
    let input = if embedded {
        let tok2vec = model.tok2vec.as_deref().ok_or_else(|| {
            Error::Component(format!("component '{name}' has no tok2vec layer"))
        })?;
        // columns_for appends ORTH when the embedded graph carries a
        // StaticVectors node (md's ner embeds one)
        let columns = nn_seam::columns_for(tok2vec).map_err(|_| {
            Error::Component(format!("component '{name}' graph has no FeatureExtractor"))
        })?;
        spacy_nn::Input::ListInts2(
            batch
                .iter()
                .map(|doc| nn_seam::feature_ids(doc, &columns))
                .collect::<Result<Vec<_>>>()?,
        )
    } else {
        // the listener chain's INPUT width (the upstream tok2vec width the
        // chain projects from — NOT the final tokvecs width: sm's parser
        // chain is listener -> Linear(96 -> 64))
        let tok2vec = model.tok2vec.as_deref().ok_or_else(|| {
            Error::Component(format!("component '{name}' has no tok2vec layer"))
        })?;
        let width = nn_seam::listener_width(tok2vec).ok_or_else(|| {
            Error::Component(format!(
                "component '{name}': cannot derive the listener input width"
            ))
        })?;
        spacy_nn::Input::List2(
            batch
                .iter()
                .zip(shared.iter())
                .map(|(doc, slot)| match slot {
                    Some(t) => Ok(t.clone()),
                    None => Ok(ndarray::Array2::zeros((doc.len(), width))),
                })
                .collect::<Result<Vec<_>>>()?,
        )
    };
    let concat = model.tokvecs(&input).map_err(Error::Syntax)?;
    let total: usize = lengths.iter().sum();
    if concat.nrows() != total {
        return Err(Error::Component(format!(
            "component '{name}': tokvecs forward returned {} rows for {total} tokens",
            concat.nrows()
        )));
    }
    let mut out = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for len in lengths {
        out.push(concat.slice(ndarray::s![offset..offset + len, ..]).to_owned());
        offset += len;
    }
    Ok(out)
}

/// Reconstruct the `PrecomputableAffine` from a ParserModel's deserialized
/// parts (same C-order layouts: w (nF*nO*nP, nI), b (nO*nP), pad (nF*nO*nP)).
pub fn lower_affine(model: &spacy_syntax::ParserModel) -> Result<spacy_nn::precompute::PrecomputableAffine> {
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
