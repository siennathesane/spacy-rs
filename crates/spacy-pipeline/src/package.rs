//! Model-package file mapping (`spacy.util.load_model_from_path` +
//! `Language.from_disk` + per-pipe `from_disk`) and per-component
//! construction glue. The en_core_web_sm-3.8.0 directory IS the layout
//! spec; every file maps to a loader path:
//!
//! ```text
//! meta.json                     -> JSON, Language.meta
//! config.cfg                    -> Config::from_str (confection)
//! tokenizer                     -> single msgpack FILE -> TokenizerFileState
//!                                  (applied on top of en::rules())
//! accuracy.json                 -> metrics only, not loaded
//! LICENSE, LICENSES_SOURCES,    -> not loaded
//! README.md
//! vocab/strings.json            -> StringStore::from_strings_json
//! vocab/lookups.bin             -> msgpack tables (lexeme_norm etc.) into
//!                                  Vocab.lookups
//! vocab/vectors                 -> .npy (0,0) float32, empty for sm: skipped
//! vocab/vectors.cfg             -> JSON {"mode": "default"}: not needed
//! vocab/key2row                 -> msgpack map (empty for sm): skipped
//! <comp>/cfg                    -> JSON component cfg (label lists, flags)
//! tagger/model                  -> thinc msgpack blob -> Layer::from_thinc_bytes
//! parser/model, parser/moves    -> thinc blob; moves msgpack {moves: json-str, cfg}
//! ner/model, ner/moves          -> same (BiluMoore transitions)
//! senter/model, senter/cfg      -> disabled in sm; constructor provided
//! tok2vec/model                 -> shared upstream tok2vec layer
//! attribute_ruler/patterns      -> msgpack list (NO cfg file)
//! lemmatizer/lookups/lookups.bin-> msgpack lemma tables (mode=rule,
//!                                  model=null: no NN)
//! entity_ruler/cfg              -> JSON {overwrite, phrase_matcher_attr,
//!                                  ent_id_sep} (EntityRuler.to_disk)
//! entity_ruler/patterns.jsonl   -> JSONL patterns (EntityRuler.to_disk)
//! entity_linker/model           -> thinc blob (spacy.EntityLinker.v2:
//!                                  tuple(tok2vec, span_maker) chain)
//! entity_linker/kb/             -> bundled KB dir (InMemoryLookupKB
//!                                  to_disk: binary `contents` +
//!                                  `strings.json`) via spacy-el
//! entity_linker/cfg             -> JSON {"overwrite": bool} (the
//!                                  from_disk cfg file REPLACES the
//!                                  constructor value)
//! lemmatizer/cfg+model+trees    -> trainable_lemmatizer (EditTreeLemmatizer):
//!                                  labels JSON, thinc blob, msgpack tree dicts
//! vocab/vectors                 -> .npy <f4 table -> spacy_vectors::Vectors
//!                                  via Vectors::from_disk (sm ships an EMPTY
//!                                  (0,0) table — loaded exactly like Python)
//! vocab/key2row                 -> msgpack int map (Vectors::from_disk)
//! vocab/vectors.cfg             -> JSON {"mode": "default"} (from_disk;
//!                                  non-default modes error)
//! ```

use crate::attributeruler::AttributeRuler;
use crate::entityruler::EntityRuler;
use crate::lemmatizer::{Lemmatizer, LemmaMode};
use crate::lookups::LemmaTables;
use crate::msgpack::{self, MsgValue};
use crate::senter::Senter;
use crate::tok2vec::Tok2Vec;
use crate::{Config, Component, Error, Result};
use ndarray::Array2;
use spacy_core::Vocab;
use spacy_nn::Layer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Scanned package layout: expected files, mapped to loader paths.
#[derive(Debug, Clone, Default)]
pub struct PackageLayout {
    pub meta_json: Option<PathBuf>,
    pub config_cfg: Option<PathBuf>,
    pub tokenizer_file: Option<PathBuf>,
    pub strings_json: Option<PathBuf>,
    /// The vocab/ directory itself (Vectors::from_disk reads vectors,
    /// keys, key2row and vectors.cfg from the directory).
    pub vocab_dir: Option<PathBuf>,
    pub vocab_lookups_bin: Option<PathBuf>,
    pub vocab_vectors: Option<PathBuf>,
    pub vocab_vectors_cfg: Option<PathBuf>,
    pub vocab_key2row: Option<PathBuf>,
    /// Component name -> directory files.
    pub components: HashMap<String, ComponentFiles>,
}

/// Files of one component directory (`tagger/`, `parser/`, ...).
#[derive(Debug, Clone, Default)]
pub struct ComponentFiles {
    pub dir: PathBuf,
    pub cfg: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub moves: Option<PathBuf>,
    /// Edit-tree file of a trainable_lemmatizer (msgpack node dicts).
    pub trees: Option<PathBuf>,
    /// msgpack patterns file (attribute_ruler).
    pub patterns: Option<PathBuf>,
    /// JSONL patterns file (entity_ruler writes `patterns.jsonl` via
    /// EntityRuler.to_disk; the `patterns` serializer is
    /// `p.with_suffix(".jsonl")`).
    pub patterns_jsonl: Option<PathBuf>,
    /// Deprecated legacy patterns file `<component>.jsonl` (sibling of the
    /// component directory; EntityRuler.from_disk branch 2).
    pub legacy_jsonl: Option<PathBuf>,
    pub lookups_bin: Option<PathBuf>,
}

/// Parse the moves file: msgpack {"moves": <json string>, "cfg": {...}}.
#[derive(Debug, Clone)]
pub struct MovesFile {
    pub moves: serde_json::Value,
    pub cfg: serde_json::Value,
}

impl MovesFile {
    pub fn from_bytes(data: &[u8]) -> Result<MovesFile> {
        let v = msgpack::decode(data)?;
        let moves_str = v
            .get("moves")
            .and_then(|m| m.as_str())
            .ok_or_else(|| Error::BadModel("moves file: missing 'moves' string".into()))?;
        let moves: serde_json::Value = serde_json::from_str(moves_str)?;
        let cfg = v
            .get("cfg")
            .map(msgvalue_to_json)
            .ok_or_else(|| Error::BadModel("moves file: missing 'cfg'".into()))?;
        Ok(MovesFile { moves, cfg })
    }
}

fn msgvalue_to_json(v: &MsgValue) -> serde_json::Value {
    match v {
        MsgValue::Nil => serde_json::Value::Null,
        MsgValue::Bool(b) => serde_json::Value::Bool(*b),
        MsgValue::Int(n) => serde_json::Value::Number((*n as i64).into()),
        MsgValue::F64(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        MsgValue::Str(s) => serde_json::Value::String(s.clone()),
        MsgValue::Array(xs) => serde_json::Value::Array(xs.iter().map(msgvalue_to_json).collect()),
        MsgValue::Map(entries) => {
            let mut m = serde_json::Map::new();
            for (k, val) in entries {
                let key = match k {
                    MsgValue::Str(s) => s.clone(),
                    MsgValue::Int(n) => n.to_string(),
                    other => format!("{other:?}"),
                };
                m.insert(key, msgvalue_to_json(val));
            }
            serde_json::Value::Object(m)
        }
    }
}

/// Walk the package directory and map every file to its loader path.
/// Mirrors `util.from_disk(path, deserializers, exclude)` dispatch:
/// files not in the map are ignored by spaCy too (accuracy.json etc.).
pub fn scan_layout(dir: &Path) -> Result<PackageLayout> {
    if !dir.is_dir() {
        return Err(Error::BadModel(format!(
            "model path is not a directory: {}",
            dir.display()
        )));
    }
    let mut layout = PackageLayout::default();
    let meta = dir.join("meta.json");
    if meta.exists() {
        layout.meta_json = Some(meta);
    }
    let cfg = dir.join("config.cfg");
    if cfg.exists() {
        layout.config_cfg = Some(cfg);
    }
    let tokenizer = dir.join("tokenizer");
    if tokenizer.is_file() {
        layout.tokenizer_file = Some(tokenizer);
    }
    let vocab = dir.join("vocab");
    if vocab.is_dir() {
        layout.vocab_dir = Some(vocab.clone());
        let strings = vocab.join("strings.json");
        if strings.exists() {
            layout.strings_json = Some(strings);
        }
        let lookups = vocab.join("lookups.bin");
        if lookups.exists() {
            layout.vocab_lookups_bin = Some(lookups);
        }
        let vectors = vocab.join("vectors");
        if vectors.exists() {
            layout.vocab_vectors = Some(vectors);
        }
        let vectors_cfg = vocab.join("vectors.cfg");
        if vectors_cfg.exists() {
            layout.vocab_vectors_cfg = Some(vectors_cfg);
        }
        let key2row = vocab.join("key2row");
        if key2row.exists() {
            layout.vocab_key2row = Some(key2row);
        }
    }
    // Component directories: any subdir of the package root except vocab/.
    let mut comp_dirs: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() && path.file_name().map(|n| n != "vocab").unwrap_or(false) {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::BadModel("non-utf8 component dir name".into()))?
                .to_string();
            comp_dirs.push((name, path));
        }
    }
    comp_dirs.sort();
    for (name, cdir) in comp_dirs {
        let mut files = ComponentFiles {
            dir: cdir.clone(),
            ..Default::default()
        };
        let cfg = cdir.join("cfg");
        if cfg.exists() {
            files.cfg = Some(cfg);
        }
        let model = cdir.join("model");
        if model.exists() {
            files.model = Some(model);
        }
        let moves = cdir.join("moves");
        if moves.exists() {
            files.moves = Some(moves);
        }
        let trees = cdir.join("trees");
        if trees.exists() {
            files.trees = Some(trees);
        }
        let patterns = cdir.join("patterns");
        if patterns.exists() {
            files.patterns = Some(patterns);
        }
        let patterns_jsonl = cdir.join("patterns.jsonl");
        if patterns_jsonl.exists() {
            files.patterns_jsonl = Some(patterns_jsonl);
        }
        let legacy_jsonl = dir.join(format!("{name}.jsonl"));
        if legacy_jsonl.is_file() {
            files.legacy_jsonl = Some(legacy_jsonl);
        }
        let lookups = cdir.join("lookups").join("lookups.bin");
        if lookups.exists() {
            files.lookups_bin = Some(lookups);
        }
        layout.components.insert(name, files);
    }
    Ok(layout)
}

/// `Parser`/`EntityRecognizer` beam settings (`Parser.__init__` cfg keys;
/// `beam_width == 1` routes to the greedy path in `Parser.predict`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamCfg {
    pub width: usize,
    pub density: f64,
    pub update_prob: f64,
}

impl Default for BeamCfg {
    fn default() -> Self {
        // the transition_parser.pyx constructor defaults; released packages
        // do not override them (en_core_web_{sm,md} cfgs carry no beam keys)
        BeamCfg {
            width: 1,
            density: 0.0,
            update_prob: 0.0,
        }
    }
}

impl BeamCfg {
    fn from_config(config: &Config, section: &str) -> BeamCfg {
        BeamCfg {
            width: config.get_int_or(section, "beam_width", 1).max(0) as usize,
            density: config.get_float_or(section, "beam_density", 0.0),
            update_prob: config.get_float_or(section, "beam_update_prob", 0.0),
        }
    }
}

/// Construct the pipeline components in config order. Returns the built
/// components, the map of upstream tok2vec layers by component name
/// (tok2vec sharing: en_core_web_sm's tagger/parser models carry a
/// Tok2VecListener node — deserialized as a passthrough by spacy-nn — so
/// callers feed the upstream tensor through [`Language::upstreams`]) and
/// the per-component beam settings of the parser/ner pipes.
pub fn build_components(
    layout: &PackageLayout,
    config: &Config,
    active: &[String],
    vocab: &Arc<Vocab>,
    tokenizer: &spacy_tokenizer::Tokenizer,
) -> Result<(
    Vec<Component>,
    HashMap<String, Arc<Layer>>,
    HashMap<String, BeamCfg>,
)> {
    let mut built = Vec::with_capacity(active.len());
    let mut upstreams: HashMap<String, Arc<Layer>> = HashMap::new();
    let mut beam_cfgs: HashMap<String, BeamCfg> = HashMap::new();
    for name in active {
        let files = layout.components.get(name).ok_or_else(|| {
            Error::BadModel(format!(
                "config lists component '{name}' but no such directory exists"
            ))
        })?;
        let factory = match config.get(&format!("components.{name}"), "factory") {
            Some(crate::ConfigValue::Str(f)) => f.clone(),
            _ => {
                return Err(Error::BadConfig(format!(
                    "component '{name}' has no factory in config"
                )))
            }
        };
        let dir_cfg = read_dir_cfg(files)?;
        let component = match factory.as_str() {
            "tok2vec" => {
                let path = files
                    .model
                    .as_ref()
                    .ok_or_else(|| Error::BadModel("tok2vec dir has no model file".into()))?;
                let layer = load_layer_at(path, vocab)?;
                upstreams.insert(name.clone(), layer.clone());
                Component::Tok2Vec(Tok2Vec::new(name, layer))
            }
            "curated_transformer" => {
                // trf packages: transformer/model is the spacy-trf blob
                // (thinc msgpack + torch.save state dict); the encoder
                // geometry comes from [components.<name>.model] (defaults =
                // roberta-base, which en_core_web_trf 3.8.0 matches exactly).
                let path = files.model.as_ref().ok_or_else(|| {
                    Error::BadModel("transformer dir has no model file".into())
                })?;
                let bytes = std::fs::read(path)?;
                let blob = spacy_trf::blob::parse_trf_blob(&bytes)?;
                let model_section = format!("components.{name}.model");
                let cfg = roberta_config_from_section(config, &model_section)?;
                let pipe = spacy_trf::pipeline::TransformerPipe::from_blob(blob, cfg)?;
                Component::Transformer(crate::transformer::Transformer::new(name, pipe))
            }
            "tagger" => {
                let layer = load_layer(files, vocab)?;
                let labels = dir_cfg
                    .as_ref()
                    .and_then(|c| c.get("labels"))
                    .and_then(|l| l.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect::<Vec<String>>()
                    })
                    .unwrap_or_default();
                // sm ships no tag_map.json (v3 folds tag->POS/morph into the
                // attribute ruler), so the default (empty) tag map applies.
                Component::Tagger(spacy_syntax::Tagger::new(
                    Some(layer),
                    labels,
                    vocab,
                ))
            }
            "parser" => {
                let blob = load_transition_blob(files, vocab)?;
                let moves = read_moves(files)?;
                let mut system = spacy_syntax::ArcEager::with_root_label(vocab.strings.add("ROOT"));
                let labels_by_action = labels_by_action(&moves)?;
                system.initialize_actions(&|s: &str| vocab.strings.add(s), &labels_by_action);
                let model = parser_model_from_blob(&blob)?;
                check_class_counts(name, system.table.len(), model.n_classes)?;
                beam_cfgs.insert(
                    name.clone(),
                    BeamCfg::from_config(config, &format!("components.{name}")),
                );
                Component::Parser(spacy_syntax::TransitionParser {
                    system,
                    model: Some(model),
                })
            }
            "ner" => {
                let blob = load_transition_blob(files, vocab)?;
                let moves = read_moves(files)?;
                let mut system = spacy_syntax::BiluMooreNer::new();
                let labels_by_action = labels_by_action(&moves)?;
                system.initialize_actions(&|s: &str| vocab.strings.add(s), &labels_by_action);
                let model = parser_model_from_blob(&blob)?;
                check_class_counts(name, system.table.len(), model.n_classes)?;
                beam_cfgs.insert(
                    name.clone(),
                    BeamCfg::from_config(config, &format!("components.{name}")),
                );
                Component::Ner(spacy_syntax::EntityRecognizer {
                    system,
                    model: Some(model),
                })
            }
            "senter" => {
                let layer = load_layer(files, vocab)?;
                let overwrite =
                    config.get_bool_or(&format!("components.{name}"), "overwrite", false);
                Component::Senter(Senter::new(name, layer, overwrite))
            }
            "spancat" | "spancat_singlelabel" => {
                let layer = load_layer(files, vocab)?;
                let cfg_json = read_dir_cfg(files)?.ok_or_else(|| {
                    Error::BadModel(format!(
                        "spancat dir {} has no cfg file",
                        files.dir.display()
                    ))
                })?;
                Component::SpanCat(crate::spancat::SpanCategorizer::new(
                    name,
                    factory.as_str(),
                    config,
                    &cfg_json,
                    layer,
                )?)
            }
            "span_finder" => {
                let layer = load_layer(files, vocab)?;
                let cfg_json = read_dir_cfg(files)?.ok_or_else(|| {
                    Error::BadModel(format!(
                        "span_finder dir {} has no cfg file",
                        files.dir.display()
                    ))
                })?;
                Component::SpanFinder(crate::spancat::SpanFinder::new(
                    name,
                    config,
                    &cfg_json,
                    layer,
                )?)
            }
            "span_ruler" => {
                // SpanRuler: cfg (spans_key, annotate_ents, overwrite,
                // phrase_matcher_attr, validate) + patterns.jsonl (or a
                // legacy sibling `<name>.jsonl`). Matcher/PhraseMatcher
                // construction mirrors add_patterns (add_patterns runs on
                // from_disk). Owns a tokenizer over the same vocab + rules
                // for phrase patterns (the nlp.pipe analog).
                let ruler_tok =
                    spacy_tokenizer::Tokenizer::new(vocab.clone(), tokenizer.rules.clone());
                let mut ruler = crate::spanruler::SpanRuler::from_config(
                    name,
                    &format!("components.{name}"),
                    config,
                    vocab.clone(),
                    ruler_tok,
                )?;
                ruler.from_disk(&files.dir)?;
                Component::SpanRuler(ruler)
            }
            "textcat" | "textcat_multilabel" => {
                // The serialized graph carries leaf kinds spacy-nn cannot
                // load (sparse_linear, para-attn, reduce_sum,
                // softmax_activation, gelu) plus with_cpu/resizable
                // wrappers — parsed by the textcat-local blob walker.
                let path = files.model.as_ref().ok_or_else(|| {
                    Error::BadModel(format!(
                        "textcat dir {} has no model file",
                        files.dir.display()
                    ))
                })?;
                let bytes = std::fs::read(path)?;
                let mut layer = crate::textcat::textcat_layer_from_thinc_bytes(&bytes)?;
                let n_cols = crate::textcat::feature_column_count(&layer);
                if n_cols > 0 {
                    if let Some(vectors) = &vocab.vectors {
                        crate::textcat::hydrate_static_vectors(
                            &mut layer,
                            vectors.clone(),
                            n_cols,
                        );
                    }
                }
                let cfg_json = read_dir_cfg(files)?.ok_or_else(|| {
                    Error::BadModel(format!(
                        "textcat dir {} has no cfg file",
                        files.dir.display()
                    ))
                })?;
                Component::TextCat(crate::textcat::TextCategorizer::new(
                    name,
                    factory.as_str(),
                    config,
                    &cfg_json,
                    layer,
                )?)
            }
            "attribute_ruler" => {
                let patterns_path = files.patterns.as_ref().ok_or_else(|| {
                    Error::BadModel("attribute_ruler dir has no patterns file".into())
                })?;
                let data = std::fs::read(patterns_path)?;
                Component::AttributeRuler(AttributeRuler::from_bytes(name, &data)?)
            }
            "entity_ruler" => {
                // factory construction from [components.<name>], then the
                // EntityRuler.from_disk semantics on the component directory
                // (cfg overrides overwrite/attr/sep; patterns.jsonl; the
                // deprecated legacy `<name>.jsonl` bypasses the cfg). The
                // ruler owns its own tokenizer over the same vocab + rules
                // (the `nlp.pipe` analog for phrase pattern docs).
                let ruler_tok = spacy_tokenizer::Tokenizer::new(vocab.clone(), tokenizer.rules.clone());
                let mut ruler =
                    EntityRuler::from_config(name, &format!("components.{name}"), config, vocab.clone(), ruler_tok)?;
                ruler.from_disk(&files.dir)?;
                Component::EntityRuler(ruler)
            }
            "entity_linker" => {
                // EntityLinker (spacy.EntityLinker.v2): model blob (the
                // tuple(tok2vec, span_maker) graph), the bundled KB dir
                // (`kb/{contents, strings.json}` — exact InMemoryLookupKB
                // binary format) and the pipe-level cfg keys from
                // [components.<name>]. Candidates resolve through the
                // spacy-el CandidateSource trait (KbCandidateSource here; an
                // external store slots in behind the same trait). The blob
                // loads as an OWNED layer (the graph is transformed, not
                // shared).
                let layer = load_transition_blob(files, vocab)?;
                let source = crate::entity_linker::load_candidate_source(vocab.clone(), &files.dir)?;
                let comp = crate::entity_linker::EntityLinker::from_config(
                    name,
                    &format!("components.{name}"),
                    config,
                    read_dir_cfg(files)?.as_ref(),
                    layer,
                    Arc::new(source),
                )?;
                Component::EntityLinker(comp)
            }
            "lemmatizer" => {
                let mode = config.get_str_or(&format!("components.{name}"), "mode", "rule");
                match mode.as_str() {
                    // mode="edit_tree" under factory "lemmatizer" is not a v3
                    // combination (Python's Lemmatizer.get_lookups_config
                    // rejects it); accepted here per the port milestone so
                    // either designation loads the EditTreeLemmatizer.
                    "edit_tree" => {
                        build_edit_tree_lemmatizer(name, files, config, vocab)?
                    }
                    "rule" | "lookup" => {
                        build_rule_lemmatizer(name, files, config, vocab, mode.as_str())?
                    }
                    "pymorphy3" => {
                        // Python: MorphAnalyzer(lang=vocab.lang) with default
                        // units; the dictionary dir resolves via
                        // SPACY_PYMORPHY_DICTS_<LANG> /
                        // SPACY_PYTHON_SITE_PACKAGES / workspace .venv (see
                        // PymorphyAnalyzer::for_lang). Lookups are unused in
                        // this mode (the model's lookups.bin is inert here).
                        let analyzer =
                            spacy_pymorphy::PymorphyAnalyzer::for_lang(&vocab.lang)?;
                        let overwrite = config
                            .get_bool_or(&format!("components.{name}"), "overwrite", false);
                        let mut lem = Lemmatizer::with_flavor(
                            name,
                            LemmaMode::Pymorphy3,
                            overwrite,
                            LemmaTables::default(),
                            crate::lemmatizer::RuleFlavor::default(),
                        );
                        lem.pymorphy = Some(Arc::new(analyzer));
                        Component::Lemmatizer(lem)
                    }
                    other => {
                        return Err(Error::Unsupported(format!("lemmatizer mode '{other}'")));
                    }
                }
            }
            "trainable_lemmatizer" => build_edit_tree_lemmatizer(name, files, config, vocab)?,
            "morphologizer" => {
                let layer = load_layer(files, vocab)?;
                let cfg_json = dir_cfg
                    .ok_or_else(|| Error::BadModel("morphologizer dir has no cfg file".into()))?;
                Component::Morphologizer(
                    crate::morphologizer::Morphologizer::from_cfg_model(name, &cfg_json, layer)?,
                )
            }
            other => {
                return Err(Error::Unsupported(format!("component factory '{other}'")));
            }
        };
        built.push(component);
    }
    Ok((built, upstreams, beam_cfgs))
}

/// Encoder geometry for a trf package from `[components.<name>.model]`
/// (spacy-curated-transformers `RobertaTransformer.v1` /
/// `BertTransformer.v1` cfg keys over the base defaults;
/// `embedding_width` is not serialized — these wheels have equal widths).
fn roberta_config_from_section(
    config: &Config,
    section: &str,
) -> Result<spacy_trf::model::RobertaConfig> {
    use spacy_trf::model::{Activation, PositionStyle, RobertaConfig};
    let hidden = config.get_int_or(section, "hidden_width", 768).max(0) as usize;
    let hidden_act = match config.get_str_or(section, "hidden_act", "gelu").as_str() {
        "gelu" => Activation::Gelu,
        "gelu_new" => Activation::GeluNew,
        "relu" => Activation::Relu,
        other => {
            return Err(Error::Unsupported(format!(
                "trf hidden activation '{other}'"
            )))
        }
    };
    Ok(RobertaConfig {
        vocab_size: config.get_int_or(section, "vocab_size", 50265).max(0) as usize,
        embedding_width: hidden,
        hidden_width: hidden,
        intermediate_width: config.get_int_or(section, "intermediate_width", 3072).max(0)
            as usize,
        num_attention_heads: config
            .get_int_or(section, "num_attention_heads", 12)
            .max(0) as usize,
        num_hidden_layers: config.get_int_or(section, "num_hidden_layers", 12).max(0)
            as usize,
        max_position_embeddings: config
            .get_int_or(section, "max_position_embeddings", 514)
            .max(0) as usize,
        model_max_length: config.get_int_or(section, "model_max_length", 512).max(0)
            as usize,
        padding_idx: config.get_int_or(section, "padding_idx", 1),
        type_vocab_size: config.get_int_or(section, "type_vocab_size", 1).max(0) as usize,
        layer_norm_eps: config.get_float_or(section, "layer_norm_eps", 1e-5),
        hidden_act,
        // Position-id style follows the serialized architecture: BERT
        // embeddings take plain arange rows (`BertEmbeddings._get_position_ids`,
        // the zh/de/ca/it/pt/es wordpiece wheels); RoBERTa embeddings compute
        // cumsum(non_pad) + padding_idx (`RobertaEmbeddings._get_position_ids`,
        // en/ca trf and the SentencePiece XLM-R/CamemBERT wheels).
        position_style: if config
            .get_str_or(section, "@architectures", "")
            .contains("BertTransformer")
        {
            PositionStyle::Arange
        } else {
            PositionStyle::CumsumPadOffset
        },
    })
}

/// The rule/lookup `Lemmatizer` (factory "lemmatizer"). The rule algorithm
/// flavor follows the language's lemmatizer subclass (lang/<lang>/lemmatizer.py).
fn build_rule_lemmatizer(
    name: &str,
    files: &ComponentFiles,
    config: &Config,
    vocab: &Arc<Vocab>,
    mode: &str,
) -> Result<Component> {
    let mode = match mode {
        "rule" => LemmaMode::Rule,
        "lookup" => LemmaMode::Lookup,
        other => {
            return Err(Error::Unsupported(format!("lemmatizer mode '{other}'")));
        }
    };
    // [components.lemmatizer] model = null for sm/md (a set model is the
    // legacy v2 trainable shape, unused in the v3 rule/lookup paths)
    let model = match config.get(&format!("components.{name}"), "model") {
        None | Some(crate::ConfigValue::Null) => None,
        _ => None,
    };
    let lookups_path = files.lookups_bin.as_ref().ok_or_else(|| {
        Error::BadModel(format!("lemmatizer mode '{mode:?}' requires lookups.bin"))
    })?;
    let data = std::fs::read(lookups_path)?;
    let tables = LemmaTables::from_bytes(&data)?;
    // Lemmatizer._validate_tables analog: rule mode requires
    // lemma_rules (E1004/E912).
    if mode == LemmaMode::Rule && tables.rules.is_empty() {
        return Err(Error::BadModel(
            "lemmatizer mode 'rule' requires the lemma_rules table".into(),
        ));
    }
    let overwrite = config.get_bool_or(&format!("components.{name}"), "overwrite", false);
    let mut lem = Lemmatizer::with_flavor(
        name,
        mode,
        overwrite,
        tables,
        crate::lemmatizer::RuleFlavor::for_lang(&vocab.lang),
    );
    lem.model = model;
    Ok(Component::Lemmatizer(lem))
}

/// The EditTreeLemmatizer (factory "trainable_lemmatizer", and
/// factory "lemmatizer" with mode="edit_tree"). Files: `cfg`
/// ({"labels": [tree ids]}), `model` (thinc blob), `trees` (msgpack node
/// dicts). The pipe-level settings come from [components.<name>]:
/// backoff (default "orth"), min_tree_freq (3), overwrite (false),
/// top_k (1).
fn build_edit_tree_lemmatizer(
    name: &str,
    files: &ComponentFiles,
    config: &Config,
    vocab: &Arc<Vocab>,
) -> Result<Component> {
    let layer = load_layer(files, vocab)?;
    let trees_path = files.trees.as_ref().ok_or_else(|| {
        Error::BadModel(format!(
            "trainable lemmatizer dir {} has no trees file",
            files.dir.display()
        ))
    })?;
    let data = std::fs::read(trees_path)?;
    let mut trees = crate::edit_tree::EditTrees::default();
    trees.from_bytes(&data, &vocab.strings)?;
    let cfg_json = read_dir_cfg(files)?.ok_or_else(|| {
        Error::BadModel(format!(
            "trainable lemmatizer dir {} has no cfg file",
            files.dir.display()
        ))
    })?;
    let labels: Vec<u32> = cfg_json
        .get("labels")
        .and_then(|l| l.as_array())
        .ok_or_else(|| Error::BadModel("trainable lemmatizer cfg has no labels list".into()))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| Error::BadModel("trainable lemmatizer labels must be tree ids (ints)".into()))
        })
        .collect::<Result<Vec<u32>>>()?;
    // Load-time validation of what Python hits as an uncaught IndexError
    // (Errors.E1030) on the first predict: labels index the trees table.
    for &id in &labels {
        if trees.node(id).is_none() {
            return Err(Error::BadModel(format!(
                "trainable lemmatizer label tree id {id} out of range ({} trees)",
                trees.len()
            )));
        }
    }
    let section = format!("components.{name}");
    let backoff = match config.get(&section, "backoff") {
        Some(crate::ConfigValue::Null) => None,
        _ => {
            let s = config.get_str_or(&section, "backoff", "orth");
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
    };
    let lem = crate::edit_tree::EditTreeLemmatizer {
        name: name.to_string(),
        model: layer,
        trees: Arc::new(trees),
        labels,
        backoff,
        min_tree_freq: config.get_int_or(&section, "min_tree_freq", 3),
        overwrite: config.get_bool_or(&section, "overwrite", false),
        top_k: config.get_int_or(&section, "top_k", 1).max(0) as usize,
    };
    Ok(Component::EditTreeLemmatizer(lem))
}

/// Inject the runtime vectors table into every StaticVectors node of a
/// freshly loaded graph (`spacy/ml/staticvectors.py` reads
/// `docs[0].vocab.vectors` at forward time; the Rust seam carries the table
/// inside the layer). The ORTH key ids travel as the extra LAST feature
/// column (`nn_seam::columns_for`), so the orth_column here is the
/// pre-append column count.
fn hydrate_static_vectors(layer: &mut Layer, vocab: &Vocab) -> Result<()> {
    if layer.has_static_vectors() {
        let vectors = vocab.vectors.as_ref().ok_or_else(|| {
            Error::BadModel(
                "model graph embeds static vectors but the package loaded no vectors table"
                    .into(),
            )
        })?;
        let n_cols = crate::nn_seam::feature_columns(layer).map_or(0, |c| c.len());
        layer.set_static_vectors(vectors.clone(), n_cols);
    }
    Ok(())
}

/// Load a component `model` file as an owned layer, hydrating static
/// vectors, then share it.
fn load_layer(files: &ComponentFiles, vocab: &Vocab) -> Result<Arc<Layer>> {
    let path = files.model.as_ref().ok_or_else(|| {
        Error::BadModel(format!(
            "component dir {} has no model file",
            files.dir.display()
        ))
    })?;
    load_layer_at(path, vocab)
}

fn load_layer_at(path: &Path, vocab: &Vocab) -> Result<Arc<Layer>> {
    let bytes = std::fs::read(path)?;
    let mut layer = Layer::from_thinc_bytes(&bytes)?;
    hydrate_static_vectors(&mut layer, vocab)?;
    Ok(Arc::new(layer))
}

/// Parser/ner model blobs: hydrate the owned layer BEFORE the parts are
/// cloned into `spacy_syntax::ParserModel` (the embedded tok2vec graph is
/// shared by reference afterwards).
fn load_transition_blob(files: &ComponentFiles, vocab: &Vocab) -> Result<Layer> {
    let path = files.model.as_ref().ok_or_else(|| {
        Error::BadModel(format!(
            "component dir {} has no model file",
            files.dir.display()
        ))
    })?;
    let bytes = std::fs::read(path)?;
    let mut blob = Layer::from_thinc_bytes(&bytes)?;
    hydrate_static_vectors(&mut blob, vocab)?;
    Ok(blob)
}

/// Moves-file counts as `labels_by_action`: one {label: freq} map per move
/// class in ascending class order (the exact shape
/// `TransitionSystem.initialize_actions` consumes to define class order).
fn labels_by_action(moves: &MovesFile) -> Result<Vec<HashMap<String, i64>>> {
    let obj = moves
        .moves
        .as_object()
        .ok_or_else(|| Error::BadModel("moves: not a map".into()))?;
    let mut classes: Vec<(usize, &serde_json::Map<String, serde_json::Value>)> = Vec::new();
    for (k, v) in obj {
        if let (Ok(c), Some(m)) = (k.parse::<usize>(), v.as_object()) {
            classes.push((c, m));
        }
    }
    classes.sort_by_key(|(c, _)| *c);
    let mut out = Vec::with_capacity(classes.len());
    for (_, labels) in classes {
        let mut m = HashMap::new();
        for (label, freq) in labels {
            let f = freq.as_i64().ok_or_else(|| {
                Error::BadModel(format!("moves: non-int frequency for label '{label}'"))
            })?;
            m.insert(label.clone(), f);
        }
        out.push(m);
    }
    Ok(out)
}

/// `Parser._ensure_labels_are_added` consistency: the moves table defines
/// the class indices and the serialized model's output width must match.
/// A mismatch is the resize path (ensure_labels_are_added / resize_model),
/// which en_core_web_sm does not need — error clearly instead.
fn check_class_counts(component: &str, moves: usize, n_classes: usize) -> Result<()> {
    if moves != n_classes {
        return Err(Error::Unsupported(format!(
            "component '{component}': moves table has {moves} classes but the model outputs {n_classes} (moves/model resize not ported)"
        )));
    }
    Ok(())
}

/// Build a `spacy_syntax::ParserModel` from the deserialized transition
/// blob (`Layer::ParserModel { tok2vec, lower: PrecomputableAffine, upper }`)
/// — the deserialization seam `ParserModel::from_parts` was written for.
/// Freshly loaded spaCy models carry no unseen classes, so the class mask
/// is left empty (no masking), matching `model.attrs["unseen_classes"]`
/// starting empty.
fn parser_model_from_blob(blob: &Layer) -> Result<spacy_syntax::ParserModel> {
    let (tok2vec, lower, upper) = blob
        .parser_parts()
        .ok_or_else(|| Error::BadModel("transition model blob: not a TransitionModel".into()))?;
    let lower_pad = Array2::from_shape_vec(
        (lower.n_f, lower.n_o * lower.n_p),
        lower.pad.clone(),
    )
    .map_err(|e| Error::BadModel(format!("transition model pad shape: {e}")))?;
    let lower_b = Array2::from_shape_vec((lower.n_o, lower.n_p), lower.b.clone())
        .map_err(|e| Error::BadModel(format!("transition model bias shape: {e}")))?;
    let (upper_w, upper_b, n_classes) = match upper {
        Some(Layer::Linear { w, b }) => (Some(w.clone()), Some(b.clone()), w.nrows()),
        // trf packages serialize "no upper layer" as a noop upper node
        // (TransitionBasedParser.v2 use_upper=false): the maxout/relu
        // lower output IS the score vector, so classes = lower.nO.
        Some(Layer::Nop) | None => (None, None, lower.n_o),
        Some(other) => {
            return Err(Error::BadModel(format!(
                "transition model upper layer unsupported: {other:?}"
            )))
        }
    };
    Ok(spacy_syntax::ParserModel::from_parts(
        Some(Arc::new(tok2vec.clone())),
        lower.n_f,
        lower.n_o,
        lower.n_p,
        lower.w.clone(),
        lower_pad,
        lower_b,
        upper_w,
        upper_b,
        Vec::new(),
        n_classes,
    ))
}

/// Read a component's `cfg` JSON file (tagger/ner/parser/senter/tok2vec/
/// morphologizer/spancat/textcat/entity_linker — every trainable pipe
/// writes one). attribute_ruler and the rule lemmatizer have none.
fn read_dir_cfg(files: &ComponentFiles) -> Result<Option<serde_json::Value>> {
    match &files.cfg {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            Ok(Some(serde_json::from_str(&text)?))
        }
        None => Ok(None),
    }
}

fn read_moves(files: &ComponentFiles) -> Result<MovesFile> {
    let path = files.moves.as_ref().ok_or_else(|| {
        Error::BadModel(format!(
            "component dir {} has no moves file",
            files.dir.display()
        ))
    })?;
    let data = std::fs::read(path)?;
    MovesFile::from_bytes(&data)
}
