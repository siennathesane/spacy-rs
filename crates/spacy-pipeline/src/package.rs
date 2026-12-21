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
//! ```

use crate::attributeruler::AttributeRuler;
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
    pub patterns: Option<PathBuf>,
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
        let patterns = cdir.join("patterns");
        if patterns.exists() {
            files.patterns = Some(patterns);
        }
        let lookups = cdir.join("lookups").join("lookups.bin");
        if lookups.exists() {
            files.lookups_bin = Some(lookups);
        }
        layout.components.insert(name, files);
    }
    Ok(layout)
}

/// Construct the pipeline components in config order. Returns the built
/// components and the map of upstream tok2vec layers by component name
/// (tok2vec sharing: en_core_web_sm's tagger/parser models carry a
/// Tok2VecListener node — deserialized as a passthrough by spacy-nn — so
/// callers feed the upstream tensor through [`Language::upstreams`]).
pub fn build_components(
    layout: &PackageLayout,
    config: &Config,
    active: &[String],
    vocab: &Arc<Vocab>,
) -> Result<(Vec<Component>, HashMap<String, Arc<Layer>>)> {
    let mut built = Vec::with_capacity(active.len());
    let mut upstreams: HashMap<String, Arc<Layer>> = HashMap::new();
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
                let bytes = std::fs::read(path)?;
                let layer = Arc::new(Layer::from_thinc_bytes(&bytes)?);
                upstreams.insert(name.clone(), layer.clone());
                Component::Tok2Vec(Tok2Vec::new(name, layer))
            }
            "tagger" => {
                let layer = load_layer(files)?;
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
                let blob = load_layer(files)?;
                let moves = read_moves(files)?;
                let mut system = spacy_syntax::ArcEager::with_root_label(vocab.strings.add("ROOT"));
                let labels_by_action = labels_by_action(&moves)?;
                system.initialize_actions(&|s: &str| vocab.strings.add(s), &labels_by_action);
                let model = parser_model_from_blob(&blob)?;
                check_class_counts(name, system.table.len(), model.n_classes)?;
                Component::Parser(spacy_syntax::TransitionParser {
                    system,
                    model: Some(model),
                })
            }
            "ner" => {
                let blob = load_layer(files)?;
                let moves = read_moves(files)?;
                let mut system = spacy_syntax::BiluMooreNer::new();
                let labels_by_action = labels_by_action(&moves)?;
                system.initialize_actions(&|s: &str| vocab.strings.add(s), &labels_by_action);
                let model = parser_model_from_blob(&blob)?;
                check_class_counts(name, system.table.len(), model.n_classes)?;
                Component::Ner(spacy_syntax::EntityRecognizer {
                    system,
                    model: Some(model),
                })
            }
            "senter" => {
                let layer = load_layer(files)?;
                let overwrite =
                    config.get_bool_or(&format!("components.{name}"), "overwrite", false);
                Component::Senter(Senter::new(name, layer, overwrite))
            }
            "attribute_ruler" => {
                let patterns_path = files.patterns.as_ref().ok_or_else(|| {
                    Error::BadModel("attribute_ruler dir has no patterns file".into())
                })?;
                let data = std::fs::read(patterns_path)?;
                Component::AttributeRuler(AttributeRuler::from_bytes(name, &data)?)
            }
            "lemmatizer" => {
                let mode = match config
                    .get_str_or(&format!("components.{name}"), "mode", "rule")
                    .as_str()
                {
                    "rule" => LemmaMode::Rule,
                    "lookup" => LemmaMode::Lookup,
                    other => {
                        return Err(Error::Unsupported(format!("lemmatizer mode '{other}'")));
                    }
                };
                // [components.lemmatizer] model = null for sm
                let model = match config.get(&format!("components.{name}"), "model") {
                    None | Some(crate::ConfigValue::Null) => None,
                    _ => return Err(Error::Unsupported("trainable lemmatizer model".into())),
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
                let overwrite =
                    config.get_bool_or(&format!("components.{name}"), "overwrite", false);
                let mut lem = Lemmatizer::new(name, mode, overwrite, tables);
                lem.model = model;
                Component::Lemmatizer(lem)
            }
            "morphologizer" => {
                let layer = load_layer(files)?;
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
    Ok((built, upstreams))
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
        Some(other) => {
            return Err(Error::BadModel(format!(
                "transition model upper layer unsupported: {other:?}"
            )))
        }
        None => (None, None, lower.n_o * lower.n_p),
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
/// morphologizer). attribute_ruler and lemmatizer have none.
fn read_dir_cfg(files: &ComponentFiles) -> Result<Option<serde_json::Value>> {
    match &files.cfg {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            Ok(Some(serde_json::from_str(&text)?))
        }
        None => Ok(None),
    }
}

fn load_layer(files: &ComponentFiles) -> Result<Arc<Layer>> {
    let path = files.model.as_ref().ok_or_else(|| {
        Error::BadModel(format!(
            "component dir {} has no model file",
            files.dir.display()
        ))
    })?;
    let bytes = std::fs::read(path)?;
    Ok(Arc::new(Layer::from_thinc_bytes(&bytes)?))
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
