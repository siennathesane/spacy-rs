//! Port of `spacy/pipeline/entityruler.py` — the rule-based `EntityRuler`
//! (spaCy v3.8.21, vendored at `vendor/spaCy`; file has no `.pyx` twin in
//! v3.8 — pipes live in `spacy/pipeline/*.py`). Factory config mirrors
//! `make_entity_ruler` (`factories.py:107-125`).
//!
//! Semantics ported exactly (line refs are entityruler.py unless noted):
//! - `match` (128-139): token-matcher matches followed by phrase-matcher
//!   matches, 0-length matches dropped, deduped through a *CPython set*
//!   (see [`cpython_set_order`]), then stable-sorted by descending length
//!   then ascending start (Python: `sorted(key=(end-start, -start),
//!   reverse=True)` — equal keys keep set iteration order, which decides
//!   same-span different-label ties);
//! - `set_annotations` (141-161): skip matches touching pre-existing
//!   `ent_type` unless `overwrite_ents`; skip matches whose first/last token
//!   was claimed by an earlier accepted match; label from `_ent_ids` (id
//!   patterns: label WITHOUT the `||id` suffix, id only lands in
//!   `token.ent_id`, which the Rust `Doc` does not model — `doc.ents`
//!   output (label/start/end/kb_id) is unaffected because the id is stored
//!   as `span_id` and `kb_id` stays 0 in Python too); pre-existing ents
//!   overlapping an accepted match are removed; final `doc.ents = existing +
//!   new` goes through `Doc::set_ents` (the ents setter + set_ents
//!   default="outside" path);
//! - `add_patterns` (246-304): string patterns → PhraseMatcher via the
//!   tokenizer (`nlp.pipe` analog), list patterns → Matcher; token entries
//!   are added before phrase entries (Python's `token_patterns +
//!   phrase_patterns` concat); entries whose `pattern` is neither str nor
//!   list are silently dropped (the elif chain at 273-278 has no else);
//!   `id` handling: token entries check `"id" in entry` (so `id: null` is
//!   recorded in `_ent_ids` and crashes set_annotations in Python — ported
//!   as an error when the match is applied), phrase entries keep the id
//!   only when truthy (`if ent_id:` at 286-288); `_create_label` (380-390)
//!   joins `label{sep}id` only for string ids;
//! - disk/bytes IO: `to_disk`/`from_disk` (476-501/432-474) write/read
//!   `<dir>/cfg` (JSON: overwrite, phrase_matcher_attr, ent_id_sep) and
//!   `<dir>/patterns.jsonl` (JSONL); a `.jsonl` path or the deprecated
//!   sibling `<dir>.jsonl` bypasses the cfg; `to_bytes`/`from_bytes`
//!   (417-430/392-415) use srsly msgpack `{"overwrite", "ent_id_sep",
//!   "phrase_matcher_attr", "patterns"}` — from_bytes restores
//!   overwrite/attr/sep AFTER loading patterns and then REPLACES the phrase
//!   matcher with a fresh empty one, so loaded phrase patterns are dropped
//!   (a real v3.8.21 quirk, verified against Python; ported as-is);
//! - `from_disk`'s directory branch rebuilds the PhraseMatcher WITHOUT
//!   validate (Python calls `PhraseMatcher(vocab, attr=...)`, validate
//!   default False) before re-adding patterns.
//!
//! Ported but unreachable/documented deviations:
//! - E097 (unsupported pattern type) is unreachable in Python too — the
//!   partition step drops such entries;
//! - int labels are accepted for matching (`_normalize_key` returns ints
//!   unchanged), but Python's `labels`/`ent_ids`/`patterns` properties
//!   crash on int keys (`ent_id_sep in l` with `l` int) and `set_annotations`
//!   raises E084 unless the int hash is a reserved symbol; the Rust port
//!   accepts them for matching and skips them in the properties;
//! - `matcher_fuzzy_compare` (levenshtein seam) has no configurable analog:
//!   the matcher crate bakes in the default comparison;
//! - `ent_ids` order: Python returns a tuple over a string `set`
//!   (PYTHONHASHSEED-randomized order); the port returns first-seen key
//!   order — compare as sets;
//! - W036 (empty-patterns warning) has no warning infrastructure;
//! - phrase pattern docs are tokenizer-only; Python's `nlp.pipe` would also
//!   run earlier pipeline components on pattern texts (relevant only for
//!   annotation-backed phrase attrs like TAG/POS).

use crate::msgpack::MsgValue;
use crate::{Component, Error, Pipe, Result};
use serde_json::Value;
use spacy_core::{Doc, Vocab};
use spacy_matcher::matcher::normalize_key;
use spacy_matcher::{Match, Matcher, PhraseMatcher};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// `DEFAULT_ENT_ID_SEP` (entityruler.py:19).
pub const DEFAULT_ENT_ID_SEP: &str = "||";

/// A pattern `label` / `id` value: JSON string or integer (Python accepts
/// `int` labels; see the module docs for the property caveats).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelValue {
    Str(String),
    Int(i64),
}

impl LabelValue {
    fn from_json(v: &Value) -> Result<LabelValue> {
        match v {
            Value::String(s) => Ok(LabelValue::Str(s.clone())),
            Value::Number(n) => n
                .as_i64()
                .map(LabelValue::Int)
                .ok_or_else(|| Error::BadModel(format!("pattern label not a string/int: {v}"))),
            _ => Err(Error::BadModel(format!(
                "pattern label not a string/int: {v}"
            ))),
        }
    }

    fn display(&self) -> String {
        match self {
            LabelValue::Str(s) => s.clone(),
            LabelValue::Int(i) => i.to_string(),
        }
    }

    /// The attr_t hash: strings through the string store, ints raw
    /// (`Matcher._normalize_key`: strings → `vocab.strings.add`, ints kept).
    fn key_hash(&self, vocab: &Vocab) -> Result<spacy_strings::HashT> {
        match self {
            LabelValue::Str(s) => Ok(normalize_key(vocab, spacy_matcher::MatchKey::Str(s.clone()))?),
            LabelValue::Int(i) => {
                if *i < 0 {
                    return Err(Error::Matcher(spacy_matcher::Error::KeyOutOfRange(*i)));
                }
                Ok(*i as u64)
            }
        }
    }

    /// The span label hash (`Span(doc, ..., label=label)`: strings interned,
    /// ints used as the raw attr value).
    fn label_hash(&self, vocab: &Vocab) -> spacy_strings::HashT {
        match self {
            LabelValue::Str(s) => vocab.strings.add(s),
            LabelValue::Int(i) => *i as u64,
        }
    }
}

/// `phrase_matcher_attr` as configured: `None` (PhraseMatcher default ORTH),
/// a token attribute name, or an int attr id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhraseAttr {
    None,
    Str(String),
    Int(i64),
}

impl PhraseAttr {
    fn from_json(v: Option<&Value>) -> PhraseAttr {
        match v {
            None | Some(Value::Null) => PhraseAttr::None,
            Some(Value::String(s)) => PhraseAttr::Str(s.clone()),
            Some(Value::Number(n)) => n
                .as_i64()
                .map(PhraseAttr::Int)
                .unwrap_or(PhraseAttr::None),
            _ => PhraseAttr::None,
        }
    }

    fn from_msg(v: Option<&MsgValue>) -> PhraseAttr {
        match v {
            None | Some(MsgValue::Nil) => PhraseAttr::None,
            Some(MsgValue::Str(s)) => PhraseAttr::Str(s.clone()),
            Some(MsgValue::Int(n)) => i64::try_from(*n).map(PhraseAttr::Int).unwrap_or(PhraseAttr::None),
            _ => PhraseAttr::None,
        }
    }

    fn to_json(&self) -> Value {
        match self {
            PhraseAttr::None => Value::Null,
            PhraseAttr::Str(s) => Value::String(s.clone()),
            PhraseAttr::Int(i) => Value::Number((*i).into()),
        }
    }
}

/// Factory/instance config (`EntityRuler.__init__`, entityruler.py:42-54;
/// factory defaults from factories.py:109-118: `phrase_matcher_attr=None`,
/// `validate=False`, `overwrite_ents=False`, `ent_id_sep="||"`). The
/// `matcher_fuzzy_compare` and `scorer` config keys are accepted but have no
/// Rust analog (see module docs).
#[derive(Debug, Clone)]
pub struct EntityRulerConfig {
    pub name: String,
    pub phrase_matcher_attr: PhraseAttr,
    pub validate: bool,
    pub overwrite_ents: bool,
    pub ent_id_sep: String,
}

impl Default for EntityRulerConfig {
    fn default() -> EntityRulerConfig {
        EntityRulerConfig {
            name: "entity_ruler".to_string(),
            phrase_matcher_attr: PhraseAttr::None,
            validate: false,
            overwrite_ents: false,
            ent_id_sep: DEFAULT_ENT_ID_SEP.to_string(),
        }
    }
}

/// The rule-based entity recognizer.
pub struct EntityRuler {
    pub name: String,
    pub validate: bool,
    /// `overwrite_ents` (`self.overwrite`).
    pub overwrite_ents: bool,
    pub ent_id_sep: String,
    pub phrase_matcher_attr: PhraseAttr,
    vocab: Arc<Vocab>,
    /// Tokenizer for phrase pattern docs (`nlp.pipe` analog).
    tokenizer: spacy_tokenizer::Tokenizer,
    matcher: Matcher,
    phrase_matcher: PhraseMatcher,
    /// `token_patterns`: joined label → raw token pattern JSON lists, in
    /// first-occurrence order (Python defaultdict insertion order).
    token_patterns: Vec<(LabelValue, Vec<Value>)>,
    /// `phrase_patterns`: joined label → source texts (`pattern.text` round
    /// trips through the tokenizer, so the text stands in for the Doc).
    phrase_patterns: Vec<(LabelValue, Vec<String>)>,
    /// `_ent_ids`: normalized joined-label hash → (ent label, id value).
    /// `Some(Value::Null)` is the `id: null` case Python records and then
    /// crashes on when the match is applied (TypeError on span_id=None).
    ent_ids: HashMap<spacy_strings::HashT, (LabelValue, Option<Value>)>,
}

impl EntityRuler {
    /// `EntityRuler(nlp, name, ...)` with a blank-English tokenizer.
    pub fn new(vocab: Arc<Vocab>, config: EntityRulerConfig) -> EntityRuler {
        let tokenizer = spacy_tokenizer::Tokenizer::new(
            vocab.clone(),
            spacy_tokenizer::en::rules(),
        );
        Self::with_tokenizer(vocab, config, tokenizer)
    }

    /// Constructor with an explicit tokenizer (package loading must tokenize
    /// phrase patterns with the package tokenizer, like `nlp.pipe`).
    pub fn with_tokenizer(
        vocab: Arc<Vocab>,
        config: EntityRulerConfig,
        tokenizer: spacy_tokenizer::Tokenizer,
    ) -> EntityRuler {
        let validate = config.validate;
        let attr = config.phrase_matcher_attr.clone();
        let matcher = Matcher::with_validate(vocab.clone(), validate);
        let phrase_matcher = phrase_matcher_for(&vocab, &attr, validate);
        EntityRuler {
            name: config.name,
            validate,
            overwrite_ents: config.overwrite_ents,
            ent_id_sep: config.ent_id_sep,
            phrase_matcher_attr: attr,
            vocab,
            tokenizer,
            matcher,
            phrase_matcher,
            token_patterns: Vec::new(),
            phrase_patterns: Vec::new(),
            ent_ids: HashMap::new(),
        }
    }

    /// Factory construction from a package config section
    /// (`[components.<name>] factory = "entity_ruler"`; the accepted keys
    /// mirror `make_entity_ruler`'s `default_config`).
    pub fn from_config(
        name: &str,
        section: &str,
        config: &crate::Config,
        vocab: Arc<Vocab>,
        tokenizer: spacy_tokenizer::Tokenizer,
    ) -> Result<EntityRuler> {
        let mut cfg = EntityRulerConfig {
            name: name.to_string(),
            ..EntityRulerConfig::default()
        };
        if let Some(v) = config.get(section, "phrase_matcher_attr") {
            cfg.phrase_matcher_attr = match v {
                crate::ConfigValue::Null => PhraseAttr::None,
                crate::ConfigValue::Str(s) => PhraseAttr::Str(s.clone()),
                crate::ConfigValue::Int(i) => PhraseAttr::Int(*i),
                other => {
                    return Err(Error::BadConfig(format!(
                        "entity_ruler phrase_matcher_attr must be null/string/int, got {other:?}"
                    )))
                }
            };
        }
        cfg.validate = config.get_bool_or(section, "validate", false);
        cfg.overwrite_ents = config.get_bool_or(section, "overwrite_ents", false);
        cfg.ent_id_sep = config.get_str_or(section, "ent_id_sep", DEFAULT_ENT_ID_SEP);
        Ok(EntityRuler::with_tokenizer(vocab, cfg, tokenizer))
    }

    /// Number of patterns (`__len__`, entityruler.py:102-106).
    pub fn len(&self) -> usize {
        let n_token: usize = self.token_patterns.iter().map(|(_, p)| p.len()).sum();
        let n_phrase: usize = self.phrase_patterns.iter().map(|(_, p)| p.len()).sum();
        n_token + n_phrase
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pattern-dict keys (token first, then phrase) in insertion order.
    fn pattern_keys(&self) -> Vec<&LabelValue> {
        self.token_patterns
            .iter()
            .map(|(k, _)| k)
            .chain(self.phrase_patterns.iter().map(|(k, _)| k))
            .collect()
    }

    /// `__contains__` (entityruler.py:108-110).
    pub fn contains(&self, label: &str) -> bool {
        self.pattern_keys()
            .iter()
            .any(|k| k == &&LabelValue::Str(label.to_string()))
    }

    /// The internal token Matcher (match-level comparisons).
    pub fn token_matcher(&self) -> &Matcher {
        &self.matcher
    }

    /// The internal PhraseMatcher.
    pub fn phrase_matcher(&self) -> &PhraseMatcher {
        &self.phrase_matcher
    }

    /// `labels` (163-181): split labels, sorted. Python crashes on int
    /// pattern keys; the port skips them.
    pub fn labels(&self) -> Vec<String> {
        let mut all = Vec::new();
        for k in self.pattern_keys() {
            if let LabelValue::Str(l) = k {
                let (label, _) = self.split_label(l);
                if !all.contains(&label) {
                    all.push(label);
                }
            }
        }
        all.sort();
        all
    }

    /// `ent_ids` (203-219): id parts of joined labels containing the sep.
    /// Python's order comes from a string set (randomized); the port keeps
    /// first-seen key order — compare as sets.
    pub fn ent_ids(&self) -> Vec<String> {
        let mut out = Vec::new();
        for k in self.pattern_keys() {
            if let LabelValue::Str(l) = k {
                if l.contains(&self.ent_id_sep) {
                    let (_, Some(ent_id)) = self.split_label(l) else {
                        continue;
                    };
                    if !out.contains(&ent_id) {
                        out.push(ent_id);
                    }
                }
            }
        }
        out
    }

    /// `patterns` (221-244): the patterns as loaded, one dict per pattern.
    /// Python crashes on int pattern keys; the port skips them. Key order
    /// within each dict follows serde_json (alphabetical) — content-equal.
    pub fn patterns(&self) -> Vec<Value> {
        let mut all = Vec::new();
        for (label, patterns) in &self.token_patterns {
            let LabelValue::Str(l) = label else { continue };
            let (ent_label, ent_id) = self.split_label(l);
            for pattern in patterns {
                all.push(pattern_dict(&ent_label, pattern.clone(), ent_id.as_deref()));
            }
        }
        for (label, patterns) in &self.phrase_patterns {
            let LabelValue::Str(l) = label else { continue };
            let (ent_label, ent_id) = self.split_label(l);
            for text in patterns {
                all.push(pattern_dict(
                    &ent_label,
                    Value::String(text.clone()),
                    ent_id.as_deref(),
                ));
            }
        }
        all
    }

    /// `_split_label` (367-378): split on the LAST `ent_id_sep`.
    fn split_label(&self, label: &str) -> (String, Option<String>) {
        if let Some(pos) = label.rfind(&self.ent_id_sep) {
            (
                label[..pos].to_string(),
                Some(label[pos + self.ent_id_sep.len()..].to_string()),
            )
        } else {
            (label.to_string(), None)
        }
    }

    /// `add_patterns` (246-304).
    pub fn add_patterns(&mut self, patterns: &[Value]) -> Result<()> {
        // partition (272-278): str → phrase, list → token, other dropped
        let mut phrase_labels: Vec<LabelValue> = Vec::new();
        let mut phrase_texts: Vec<String> = Vec::new();
        let mut phrase_ids: Vec<Option<Value>> = Vec::new();
        let mut token_entries: Vec<(LabelValue, Value, Option<Value>)> = Vec::new();
        for entry in patterns {
            let obj = entry
                .as_object()
                .ok_or_else(|| Error::BadModel("entity_ruler pattern entry must be a dict".into()))?;
            let label = obj
                .get("label")
                .ok_or_else(|| Error::BadModel("entity_ruler pattern entry missing 'label'".into()))?;
            let label_v = LabelValue::from_json(label)?;
            let pattern = obj.get("pattern").ok_or_else(|| {
                Error::BadModel("entity_ruler pattern entry missing 'pattern'".into())
            })?;
            match pattern {
                Value::String(text) => {
                    phrase_labels.push(label_v);
                    phrase_texts.push(text.clone());
                    // entry.get("id") — absent and null are equivalent here
                    phrase_ids.push(obj.get("id").cloned());
                }
                Value::Array(_) => {
                    token_entries.push((label_v, pattern.clone(), obj.get("id").cloned()));
                }
                _ => {} // silently dropped (elif chain has no else)
            }
        }
        // phrase patterns (280-288): `nlp.pipe(phrase_pattern_texts)` analog —
        // tokenize each text in order; the per-entry dict gets "id" only when
        // truthy
        let mut phrase_entries: Vec<(LabelValue, String, Option<Value>)> = Vec::new();
        for (i, label_v) in phrase_labels.into_iter().enumerate() {
            phrase_entries.push((
                label_v,
                phrase_texts[i].clone(),
                phrase_ids[i].clone().filter(py_truthy),
            ));
        }
        // combined loop (289-304): token entries first, then phrase entries
        for (label_v, pattern, id_v) in token_entries {
            self.add_one(&label_v, id_v, PatternInput::Token(pattern))?;
        }
        for (label_v, text, id_v) in phrase_entries {
            self.add_one(&label_v, id_v, PatternInput::Phrase(text))?;
        }
        Ok(())
    }

    /// One iteration of the combined add loop (289-304) plus `_create_label`
    /// (380-390) and the `_ent_ids` bookkeeping (291-295).
    fn add_one(
        &mut self,
        label: &LabelValue,
        id: Option<Value>,
        pattern: PatternInput,
    ) -> Result<()> {
        let mut key = match label {
            LabelValue::Str(s) => spacy_matcher::MatchKey::Str(s.clone()),
            LabelValue::Int(i) => spacy_matcher::MatchKey::Int(*i),
        };
        let mut joined_value = label.clone();
        if let Some(id) = &id {
            // token entries: `if "id" in entry` (id: null enters here too);
            // phrase entries: id present only when truthy
            if let Value::String(id_s) = id {
                // _create_label: f"{label}{sep}{ent_id}" — always a string
                let joined = format!("{}{}{}", label.display(), self.ent_id_sep, id_s);
                key = spacy_matcher::MatchKey::Str(joined.clone());
                joined_value = LabelValue::Str(joined);
            }
            let key_hash = joined_value.key_hash(&self.vocab)?;
            self.ent_ids.insert(key_hash, (label.clone(), Some(id.clone())));
        }
        match pattern {
            PatternInput::Token(pattern_json) => {
                push_or_append(&mut self.token_patterns, joined_value, pattern_json.clone());
                let tp = spacy_matcher::TokenPattern::from_json(&pattern_json)?;
                self.matcher.add(key, vec![tp])?;
            }
            PatternInput::Phrase(text) => {
                push_or_append(&mut self.phrase_patterns, joined_value, text.clone());
                let key_str = match &key {
                    spacy_matcher::MatchKey::Str(s) => s.clone(),
                    // PhraseMatcher keys are strings (int label → TypeError)
                    spacy_matcher::MatchKey::Int(_) => {
                        return Err(Error::Component(
                            "entity_ruler: PhraseMatcher.add requires string keys (int label)"
                                .into(),
                        ));
                    }
                };
                let doc = self.tokenizer.tokenize(&text);
                self.phrase_matcher.add(&key_str, &[doc])?;
            }
        }
        Ok(())
    }

    /// `clear` (306-318): reset everything; the phrase matcher keeps the
    /// current attr and validate flag.
    pub fn clear(&mut self) {
        self.token_patterns = Vec::new();
        self.phrase_patterns = Vec::new();
        self.ent_ids = HashMap::new();
        self.matcher = Matcher::with_validate(self.vocab.clone(), self.validate);
        self.phrase_matcher = phrase_matcher_for(&self.vocab, &self.phrase_matcher_attr, self.validate);
    }

    /// `remove` (320-360): drop patterns by ent id.
    pub fn remove(&mut self, ent_id: &str) -> Result<()> {
        let mut created_labels: Vec<String> = Vec::new();
        for (label, id) in self.ent_ids.values() {
            // Python: eid == ent_id (string equality; non-str ids never match)
            if matches!(id, Some(Value::String(s)) if s == ent_id) {
                created_labels.push(format!(
                    "{}{}{}",
                    label.display(),
                    self.ent_id_sep,
                    ent_id
                ));
            }
        }
        if created_labels.is_empty() {
            return Err(Error::Component(format!(
                "[E1024] A pattern with ID '{ent_id}' is not present in '{}' patterns.",
                self.name
            )));
        }
        let created: Vec<LabelValue> = created_labels
            .iter()
            .map(|l| LabelValue::Str(l.clone()))
            .collect();
        self.phrase_patterns
            .retain(|(k, _)| !created.contains(k));
        self.token_patterns.retain(|(k, _)| !created.contains(k));
        for label in &created_labels {
            if self.phrase_matcher.contains(label) {
                self.phrase_matcher.remove(label)?;
            } else {
                self.matcher.remove(spacy_matcher::MatchKey::Str(label.clone()))?;
            }
        }
        Ok(())
    }

    /// `match` (128-139): raw matcher emission → CPython-set dedup →
    /// stable sort by (descending length, ascending start).
    pub fn find_matches(&self, doc: &Doc) -> Result<Vec<Match>> {
        let mut raw: Vec<Match> = self.matcher.call(doc)?;
        raw.extend(self.phrase_matcher.call(doc));
        let filtered: Vec<(u64, u64, u64)> = raw
            .iter()
            .filter(|m| m.start != m.end)
            .map(|m| (m.pattern, m.start as u64, m.end as u64))
            .collect();
        let ordered = cpython_set_order(&filtered);
        let mut out: Vec<Match> = ordered
            .into_iter()
            .map(|(pattern, start, end)| Match {
                pattern,
                start: start as usize,
                end: end as usize,
            })
            .collect();
        // sorted(key=(end-start, -start), reverse=True) == ascending
        // (-len, start); Rust sort is stable, preserving set order for ties
        out.sort_by(|a, b| {
            let ka = (-((a.end - a.start) as i64), a.start as i64);
            let kb = (-((b.end - b.start) as i64), b.start as i64);
            ka.cmp(&kb)
        });
        Ok(out)
    }

    /// `set_annotations` (141-161).
    pub fn set_annotations(&self, doc: &mut Doc, matches: &[Match]) -> Result<()> {
        let mut entities: Vec<(usize, usize, spacy_strings::HashT)> = doc
            .ents()
            .iter()
            .map(|e| (e.start, e.end, e.label))
            .collect();
        let mut new_entities: Vec<(usize, usize, spacy_strings::HashT)> = Vec::new();
        let mut seen_tokens: HashSet<usize> = HashSet::new();
        for m in matches {
            let (start, end) = (m.start, m.end);
            // any(t.ent_type for t in doc[start:end]) and not overwrite
            if !self.overwrite_ents && (start..end).any(|i| doc.ent_type(i) != 0) {
                continue;
            }
            // boundaries inclusive: first/last token must be unclaimed
            if seen_tokens.contains(&start) || seen_tokens.contains(&(end - 1)) {
                continue;
            }
            let label = match self.ent_ids.get(&m.pattern) {
                Some((ent_label, ent_id)) => {
                    // span_id only lands in token.ent_id (not modeled by the
                    // Rust Doc); None/invalid values crash Python at this
                    // exact spot (TypeError) — mirrored as an error
                    ent_id_hash(&self.vocab, ent_id.as_ref())?;
                    ent_label.label_hash(&self.vocab)
                }
                None => m.pattern,
            };
            new_entities.push((start, end, label));
            entities.retain(|&(es, ee, _)| !(es < end && ee > start));
            seen_tokens.extend(start..end);
        }
        entities.extend(new_entities);
        doc.set_ents(&entities);
        Ok(())
    }

    /// `to_disk` (476-501): a `.jsonl` path gets the patterns only;
    /// otherwise `<dir>/cfg` + `<dir>/patterns.jsonl`.
    pub fn to_disk(&self, path: &Path) -> Result<()> {
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            write_patterns_jsonl(path, &self.patterns())?;
            return Ok(());
        }
        // util.to_disk: mkdir when missing
        std::fs::create_dir_all(path)?;
        let cfg = serde_json::json!({
            "overwrite": self.overwrite_ents,
            "phrase_matcher_attr": self.phrase_matcher_attr.to_json(),
            "ent_id_sep": self.ent_id_sep,
        });
        std::fs::write(path.join("cfg"), serde_json::to_string_pretty(&cfg)?)?;
        write_patterns_jsonl(&path.join("patterns.jsonl"), &self.patterns())?;
        Ok(())
    }

    /// `from_disk` (432-474): `.jsonl` path → patterns only (E1023 when
    /// missing); deprecated sibling `<dir>.jsonl` → patterns only; directory
    /// → cfg (overwrite/attr/sep) then patterns.jsonl.
    pub fn from_disk(&mut self, path: &Path) -> Result<()> {
        self.clear();
        if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            if !path.is_file() {
                return Err(Error::BadModel(format!(
                    "[E1023] Couldn't read EntityRuler from {}: This file doesn't exist.",
                    path.display()
                )));
            }
            let patterns = read_jsonl(path)?;
            return self.add_patterns(&patterns);
        }
        let depr = path.with_extension("jsonl");
        if depr.is_file() {
            let patterns = read_jsonl(&depr)?;
            return self.add_patterns(&patterns);
        }
        if path.is_dir() {
            let cfg_text = std::fs::read_to_string(path.join("cfg"))?;
            let cfg: Value = serde_json::from_str(&cfg_text)?;
            self.overwrite_ents = cfg
                .get("overwrite")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            self.phrase_matcher_attr = PhraseAttr::from_json(cfg.get("phrase_matcher_attr"));
            self.ent_id_sep = cfg
                .get("ent_id_sep")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| DEFAULT_ENT_ID_SEP.to_string());
            // note: rebuilt WITHOUT validate, exactly like Python
            self.phrase_matcher =
                phrase_matcher_for(&self.vocab, &self.phrase_matcher_attr, false);
            let patterns = read_jsonl(&path.join("patterns.jsonl"))?;
            return self.add_patterns(&patterns);
        }
        Err(Error::BadModel(format!(
            "[E146] Could not access {}.",
            path.display()
        )))
    }

    /// `to_bytes` (417-430): srsly msgpack dict, keys in Python's insertion
    /// order (overwrite, ent_id_sep, phrase_matcher_attr, patterns).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        mp::map(&mut out, 4);
        mp::str(&mut out, "overwrite");
        mp::bool(&mut out, self.overwrite_ents);
        mp::str(&mut out, "ent_id_sep");
        mp::str(&mut out, &self.ent_id_sep);
        mp::str(&mut out, "phrase_matcher_attr");
        mp::json(&mut out, &self.phrase_matcher_attr.to_json());
        mp::str(&mut out, "patterns");
        let patterns = self.patterns();
        mp::json(&mut out, &Value::Array(patterns));
        Ok(out)
    }

    /// `from_bytes` (392-415). The dict branch restores overwrite/attr/sep
    /// AFTER add_patterns and REPLACES the phrase matcher with an empty one —
    /// the v3.8.21 behavior that drops loaded phrase patterns (ported as-is;
    /// verified against Python).
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let cfg = crate::msgpack::decode(bytes)?;
        self.clear();
        match cfg {
            MsgValue::Map(_) => {
                let patterns_value = cfg.get("patterns").ok_or_else(|| {
                    Error::BadModel(
                        "entity_ruler from_bytes: dict payload has no 'patterns' key \
                         (Python: TypeError iterating dict keys)"
                            .into(),
                    )
                })?;
                let patterns = msg_to_json_vec(patterns_value)?;
                self.add_patterns(&patterns)?;
                self.overwrite_ents = cfg
                    .get("overwrite")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                self.phrase_matcher_attr = PhraseAttr::from_msg(cfg.get("phrase_matcher_attr"));
                // Python: PhraseMatcher(vocab, attr=...) — validate=False
                self.phrase_matcher =
                    phrase_matcher_for(&self.vocab, &self.phrase_matcher_attr, false);
                self.ent_id_sep = cfg
                    .get("ent_id_sep")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| DEFAULT_ENT_ID_SEP.to_string());
            }
            MsgValue::Array(_) => {
                let patterns = msg_to_json_vec(&cfg)?;
                self.add_patterns(&patterns)?;
            }
            _ => {
                return Err(Error::BadModel(
                    "entity_ruler from_bytes: payload must be a dict or list".into(),
                ));
            }
        }
        Ok(())
    }

    /// `initialize` (183-201): training seam — clear + optional patterns
    /// (the `get_examples` sample is unused by this component).
    pub fn initialize(&mut self, patterns: Option<&[Value]>) -> Result<()> {
        self.clear();
        if let Some(patterns) = patterns {
            self.add_patterns(patterns)?;
        }
        Ok(())
    }
}

/// One pending pattern in the combined add loop.
enum PatternInput {
    Token(Value),
    Phrase(String),
}

impl Pipe for EntityRuler {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        let matches = self.find_matches(doc)?;
        self.set_annotations(doc, &matches)
    }
}

impl From<EntityRuler> for Component {
    fn from(e: EntityRuler) -> Component {
        Component::EntityRuler(e)
    }
}

/// Build the PhraseMatcher for an attr setting (`PhraseMatcher(vocab,
/// attr=..., validate=...)`: None → default ORTH; str → resolved name; int →
/// raw attr id, which never carries validate in Python either).
fn phrase_matcher_for(
    vocab: &Arc<Vocab>,
    attr: &PhraseAttr,
    validate: bool,
) -> PhraseMatcher {
    match attr {
        PhraseAttr::None => PhraseMatcher::new(vocab.clone(), "ORTH")
            .expect("ORTH is a valid PhraseMatcher attr"),
        PhraseAttr::Str(s) => PhraseMatcher::with_attr(vocab.clone(), s, validate)
            .expect("phrase_matcher_attr name"),
        PhraseAttr::Int(i) => PhraseMatcher::with_attr_id(vocab.clone(), *i as u64),
    }
}

/// Python truthiness for a JSON value (used by the phrase-entry id filter
/// `if ent_id:` and the patterns property `if ent_id:`).
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn push_or_append<T>(store: &mut Vec<(LabelValue, Vec<T>)>, key: LabelValue, value: T) {
    for (k, v) in store.iter_mut() {
        if *k == key {
            v.push(value);
            return;
        }
    }
    store.push((key, vec![value]));
}

/// `p = {"label": ..., "pattern": ...}; if ent_id: p["id"] = ent_id`
/// (id only when truthy — entityruler.py:233-236/239-243).
fn pattern_dict(ent_label: &str, pattern: Value, ent_id: Option<&str>) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("label".into(), Value::String(ent_label.to_string()));
    obj.insert("pattern".into(), pattern);
    if let Some(id) = ent_id.filter(|s| py_truthy(&Value::String((*s).to_string()))) {
        obj.insert("id".into(), Value::String(id.to_string()));
    }
    Value::Object(obj)
}

/// span_id resolution: str → string hash; int (incl. bool) → raw value;
/// null/non-int (Python `Span(span_id=None)` / floats) → the TypeError path.
fn ent_id_hash(
    vocab: &Vocab,
    id: Option<&Value>,
) -> Result<spacy_strings::HashT> {
    match id {
        None => Ok(0),
        Some(Value::String(s)) => Ok(vocab.strings.add(s)),
        Some(Value::Bool(b)) => Ok(*b as u64),
        Some(Value::Number(n)) => n.as_u64().ok_or_else(|| {
            Error::Component(format!(
                "entity_ruler: invalid span id {n} (Python: TypeError converting to attr_t)"
            ))
        }),
        _ => Err(Error::Component(
            "entity_ruler: invalid span id (Python: TypeError: an integer is required)".into(),
        )),
    }
}

fn write_patterns_jsonl(path: &Path, patterns: &[Value]) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    for p in patterns {
        writeln!(f, "{p}")?;
    }
    Ok(())
}

/// srsly.read_jsonl: one JSON value per line, blank lines skipped.
fn read_jsonl(path: &Path) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line)?);
    }
    Ok(out)
}

/// msgpack value → JSON (patterns payloads; msgpack map keys decoded as str).
fn msg_to_json_vec(v: &MsgValue) -> Result<Vec<Value>> {
    let arr = v
        .as_array()
        .ok_or_else(|| Error::BadModel("entity_ruler: patterns must be a list".into()))?;
    arr.iter().map(msg_to_json).collect()
}

fn msg_to_json(v: &MsgValue) -> Result<Value> {
    Ok(match v {
        MsgValue::Nil => Value::Null,
        MsgValue::Bool(b) => Value::Bool(*b),
        MsgValue::Int(n) => {
            if let Ok(i) = i64::try_from(*n) {
                Value::Number(i.into())
            } else if let Ok(u) = u64::try_from(*n) {
                Value::Number(u.into())
            } else {
                Value::Number(
                    serde_json::Number::from_f64(*n as f64).unwrap_or_else(|| 0.into()),
                )
            }
        }
        MsgValue::F64(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        MsgValue::Str(s) => Value::String(s.clone()),
        MsgValue::Array(xs) => Value::Array(
            xs.iter()
                .map(|x| msg_to_json(x).unwrap_or(Value::Null))
                .collect(),
        ),
        MsgValue::Map(entries) => {
            let mut m = serde_json::Map::new();
            for (k, val) in entries {
                let key = match k {
                    MsgValue::Str(s) => s.clone(),
                    other => format!("{other:?}"),
                };
                m.insert(key, msg_to_json(val)?);
            }
            Value::Object(m)
        }
    })
}

/// Minimal msgpack encoder subset used by `to_bytes` (srsly-compatible:
/// str maps, minimal-size ints, f64 doubles).
mod mp {
    use serde_json::Value;

    pub fn map(out: &mut Vec<u8>, n: usize) {
        if n < 16 {
            out.push(0x80 | n as u8);
        } else if n <= u16::MAX as usize {
            out.push(0xde);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        } else {
            out.push(0xdf);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        }
    }

    pub fn arr(out: &mut Vec<u8>, n: usize) {
        if n < 16 {
            out.push(0x90 | n as u8);
        } else if n <= u16::MAX as usize {
            out.push(0xdc);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        } else {
            out.push(0xdd);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        }
    }

    pub fn str(out: &mut Vec<u8>, s: &str) {
        let b = s.as_bytes();
        let n = b.len();
        if n < 32 {
            out.push(0xa0 | n as u8);
        } else if n <= u8::MAX as usize {
            out.push(0xd9);
            out.push(n as u8);
        } else if n <= u16::MAX as usize {
            out.push(0xda);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        } else {
            out.push(0xdb);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        }
        out.extend_from_slice(b);
    }

    pub fn bool(out: &mut Vec<u8>, b: bool) {
        out.push(if b { 0xc3 } else { 0xc2 });
    }

    fn uint(out: &mut Vec<u8>, n: u64) {
        if n < 128 {
            out.push(n as u8);
        } else if n <= u8::MAX as u64 {
            out.push(0xcc);
            out.push(n as u8);
        } else if n <= u16::MAX as u64 {
            out.push(0xcd);
            out.extend_from_slice(&(n as u16).to_be_bytes());
        } else if n <= u32::MAX as u64 {
            out.push(0xce);
            out.extend_from_slice(&(n as u32).to_be_bytes());
        } else {
            out.push(0xcf);
            out.extend_from_slice(&n.to_be_bytes());
        }
    }

    pub fn json(out: &mut Vec<u8>, v: &Value) {
        match v {
            Value::Null => out.push(0xc0),
            Value::Bool(b) => bool(out, *b),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    if i >= 0 {
                        uint(out, i as u64);
                    } else if i >= -32 {
                        // negative fixint (two's complement byte)
                        out.push(i as u8);
                    } else if i >= i8::MIN as i64 {
                        out.push(0xd0);
                        out.push((i as i8) as u8);
                    } else if i >= i16::MIN as i64 {
                        out.push(0xd1);
                        out.extend_from_slice(&(i as i16).to_be_bytes());
                    } else if i >= i32::MIN as i64 {
                        out.push(0xd2);
                        out.extend_from_slice(&(i as i32).to_be_bytes());
                    } else {
                        out.push(0xd3);
                        out.extend_from_slice(&i.to_be_bytes());
                    }
                } else if let Some(u) = n.as_u64() {
                    uint(out, u);
                } else if let Some(f) = n.as_f64() {
                    out.push(0xcb);
                    out.extend_from_slice(&f.to_bits().to_be_bytes());
                } else {
                    out.push(0xc0);
                }
            }
            Value::String(s) => str(out, s),
            Value::Array(xs) => {
                arr(out, xs.len());
                for x in xs {
                    json(out, x);
                }
            }
            Value::Object(entries) => {
                map(out, entries.len());
                for (k, val) in entries {
                    str(out, k);
                    json(out, val);
                }
            }
        }
    }
}

// --------------------------------------------------------------------------
// CPython set iteration order for the match dedup (`set(...)` in match(),
// entityruler.py:134-138). CPython's set is a hash table with open
// addressing; iteration goes slot 0..size. Reproduced here because the
// sort in `match` is stable, so for two matches on the SAME span with
// different labels (equal sort keys) the winner is whichever comes first
// in the set's slot order.
//
// Constants/algorithm per CPython 3.12 Objects/setobject.c:
// - table starts at PySet_MINSIZE (8), grows via set_add_entry when
//   fill*5 >= mask*3 (mask = size-1) to the smallest power of two >
//   used*4 (used>50000 path unreachable here), re-inserting in old slot
//   order (set_table_resize → set_insert_clean);
// - probing: slot = hash & mask, then up to LINEAR_PROBES (9) in-table
//   follow-ups, then i = (i*5 + 1 + perturb) & mask with perturb >>= 5;
// - entry hash for `(m_id, start, end)` tuples: CPython tuplehash (the
//   xxHash-based algorithm over per-element hashes, with the length term
//   `n ^ (XXPRIME_5 ^ 3527539)`); element hashes for ints are the value
//   modulo 2^61-1 (PyLong hash). Validated by entityruler_set_order.json
//   (150 Python-generated set orders).
// --------------------------------------------------------------------------
pub mod cpython {
    const LINEAR_PROBES: usize = 9;
    const PERTURB_SHIFT: u32 = 5;
    const MINSIZE: usize = 8;
    // _PyHASH_XXPRIME_1/2/5 from CPython Objects/tupleobject.c
    const XX1: u64 = 11400714785074694791;
    const XX2: u64 = 14029467366897019727;
    const XX5: u64 = 2870177450012600261;

    /// PyLong hash for a non-negative int.
    fn int_hash(v: u64) -> u64 {
        const MOD: u64 = (1u64 << 61) - 1;
        v % MOD
    }

    /// CPython tuplehash for a 3-tuple of ints (as Py_uhash_t bit pattern):
    /// `acc = XX5; for lane: acc += lane*XX2; acc = rotl31(acc); acc *= XX1;`
    /// then `acc += n ^ (XX5 ^ 3527539)`.
    pub fn tuple3_hash(t: (u64, u64, u64)) -> u64 {
        let mut acc = XX5;
        for lane in [t.0, t.1, t.2] {
            let lane = int_hash(lane);
            acc = acc.wrapping_add(lane.wrapping_mul(XX2));
            acc = acc.rotate_left(31);
            acc = acc.wrapping_mul(XX1);
        }
        acc = acc.wrapping_add(3u64 ^ XX5 ^ 3527539);
        if acc == u64::MAX {
            return 1546275796;
        }
        acc
    }

    /// One probe chain: insert `(h, idx)` if no equal entry is already
    /// stored (equal = same hash AND same tuple), returning whether a
    /// duplicate was found. Mirrors set_add_entry's probe order.
    fn probe_insert(
        slots: &mut [Option<(u64, usize)>],
        h: u64,
        idx: usize,
        entries: &[(u64, u64, u64)],
    ) -> bool {
        let mask = slots.len() - 1;
        let mut i = (h as usize) & mask;
        let mut perturb = h as usize;
        loop {
            let probes = if i + LINEAR_PROBES <= mask { LINEAR_PROBES } else { 0 };
            for step in 0..=probes {
                let j = i + step;
                match slots[j] {
                    None => {
                        slots[j] = Some((h, idx));
                        return false;
                    }
                    Some((eh, held)) if eh == h && entries[held] == entries[idx] => {
                        return true;
                    }
                    _ => {}
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Dedup `entries` like Python's `set(...)` and return the distinct
    /// values in CPython set iteration order (table slot order).
    pub fn set_order(entries: &[(u64, u64, u64)]) -> Vec<(u64, u64, u64)> {
        let mut size = MINSIZE;
        let mut slots: Vec<Option<(u64, usize)>> = vec![None; size];
        let mut fill = 0usize;
        let mut used = 0usize;
        for idx in 0..entries.len() {
            let h = tuple3_hash(entries[idx]);
            if !probe_insert(&mut slots, h, idx, entries) {
                fill += 1;
                used += 1;
            }
            let mask = size - 1;
            if fill * 5 >= mask * 3 {
                // set_table_resize(so, used > 50000 ? used*2 : used*4)
                let minused = used * 4;
                let mut newsize = MINSIZE;
                while newsize <= minused {
                    newsize <<= 1;
                }
                let old = std::mem::replace(&mut slots, vec![None; newsize]);
                size = newsize;
                // re-insert in old-table slot order (set_insert_clean)
                for (h_old, idx_old) in old.into_iter().flatten() {
                    let _ = probe_insert(&mut slots, h_old, idx_old, entries);
                }
            }
        }
        slots
            .into_iter()
            .flatten()
            .map(|(_, idx)| entries[idx])
            .collect()
    }
}

/// Dedup + order like Python's `set(entries)` (see [`cpython`] docs).
fn cpython_set_order(entries: &[(u64, u64, u64)]) -> Vec<(u64, u64, u64)> {
    cpython::set_order(entries)
}
