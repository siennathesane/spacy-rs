//! Port of `spacy/pipeline/span_ruler.py` — the rule-based `SpanRuler`
//! (factory "span_ruler"), spaCy v3.8.21, inference only.
//!
//! v3.8.21 semantics (the component is MATCHER-ONLY: no model mode — the
//! `threshold` / `max_positive` / spancat-style model spans of the v2
//! nightly never landed in the v3 line; `spacy/pipeline/span_ruler.py`
//! carries exactly one `match` path):
//! - `match` (227-246): token-Matcher matches then PhraseMatcher matches,
//!   0-length matches dropped (`if start != end`), deduped through a CPython
//!   set of `Span(doc, start, end, label, span_id)` objects — the Span
//!   hash/eq key is (start_char, end_char, label, kb_id, span_id) — then
//!   `sorted()` (Span.__richcmp__ tuple order). All dedup survivors have
//!   distinct keys, so the sorted output is fully deterministic (no CPython
//!   set-order dependence).
//! - `set_annotations` (248-268): when `spans_key` is set, `doc.spans[key]`
//!   = existing-group spans (kept when `overwrite` is false) + the matches
//!   (spans_filter applied when configured); when `annotate_ents`, the
//!   default `ents_filter` (`spacy.first_longest_spans_filter.v1` =
//!   `util.filter_chain_spans`) merges existing ents + matches and
//!   `doc.ents = sorted(spans)`.
//! - `add_patterns` (322-368): the matcher key is
//!   `repr((label, id))` — e.g. `('ORG', 'apple')`, `('ORG', '')` — and
//!   `_match_label_id_map` maps that key hash to {label, id}; the Span is
//!   built with the ORIGINAL label/id (not the repr). `id` defaults to ""
//!   (entry.get("id", "")); non-default ids become the span's `id`.
//! - Filters: `spans_filter` defaults to None (no filtering); the
//!   registered misc filters (`spacy.first_longest_spans_filter.v1` =
//!   filter_chain_spans, `spacy.prioritize_new_ents_filter.v1`,
//!   `spacy.prioritize_existing_ents_filter.v1`) are ported; unknown
//!   registrations error.
//!
//! Deviations (documented, unreachable or no Rust analog):
//! - `matcher_fuzzy_compare` (levenshtein seam): the matcher crate bakes in
//!   the default comparison;
//! - W036 (empty patterns warning) has no warning infrastructure;
//! - `doc.ents` assignment loses per-span kb_id (the Rust Doc models no
//!   ent kb_id; the filter output carries none anyway);
//! - `validate=True` pattern validation messages are the matcher crate's.

use crate::{Component, Error, Pipe, Result};
use serde_json::Value;
use spacy_core::{Doc, SpanData, Vocab};
use spacy_matcher::{Match, Matcher, PhraseMatcher};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// `DEFAULT_SPANS_KEY` (span_ruler.py:33).
pub const DEFAULT_SPANS_KEY: &str = "ruler";

/// `phrase_matcher_attr` as configured (same shape as the entity_ruler's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhraseAttr {
    None,
    Str(String),
    Int(i64),
}

/// The registered `@misc` span/ents filters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpansFilter {
    /// config None / absent.
    None,
    /// `spacy.first_longest_spans_filter.v1` = `util.filter_chain_spans`.
    FirstLongest,
    /// `spacy.prioritize_new_ents_filter.v1`.
    PrioritizeNewEnts,
    /// `spacy.prioritize_existing_ents_filter.v1`.
    PrioritizeExistingEnts,
}

impl SpansFilter {
    fn from_json(v: Option<&Value>) -> Result<SpansFilter> {
        match v {
            None | Some(Value::Null) => Ok(SpansFilter::None),
            Some(Value::String(s)) => match s.as_str() {
                "spacy.first_longest_spans_filter.v1" => Ok(SpansFilter::FirstLongest),
                "spacy.prioritize_new_ents_filter.v1" => Ok(SpansFilter::PrioritizeNewEnts),
                "spacy.prioritize_existing_ents_filter.v1" => Ok(SpansFilter::PrioritizeExistingEnts),
                other => Err(Error::Unsupported(format!("span_ruler filter '{other}'"))),
            },
            Some(Value::Object(map)) => {
                // {"@misc": "spacy.<name>.v1"}
                let name = map
                    .get("@misc")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| Error::BadConfig("span_ruler filter object needs '@misc'".into()))?;
                Self::from_json(Some(&Value::String(name.to_string())))
            }
            Some(other) => Err(Error::BadConfig(format!(
                "span_ruler filter must be null or a registered @misc, got {other}"
            ))),
        }
    }
}

/// A pattern `label`/`id` pair (the repr-tuple matcher key source).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelId {
    pub label: Value,
    pub id: Value,
}

impl LabelId {
    /// Python `repr(("ORG", "apple"))` — `('ORG', 'apple')`. Strings single-
    /// quoted (with Python's repr escaping), ints bare, True/False/None
    /// capitalized (a dict value could carry any JSON type; the matcher
    /// treats non-str/int gracefully via the raw repr).
    fn repr(&self) -> String {
        format!(
            "({}, {})",
            py_repr(&self.label),
            py_repr(&self.id)
        )
    }

    /// The matcher key hash (`vocab.strings.as_int(repr_label)`).
    fn key_hash(&self, vocab: &Vocab) -> Result<spacy_strings::HashT> {
        Ok(vocab.strings.add(&self.repr()))
    }

    /// The Span label attr (`Span(doc, ..., label=label)`): strings interned,
    /// ints raw.
    fn label_hash(&self, vocab: &Vocab) -> Result<spacy_strings::HashT> {
        value_attr(&self.label, vocab)
    }

    /// The Span span_id attr (`Span(..., span_id=id)`).
    fn span_id_hash(&self, vocab: &Vocab) -> Result<spacy_strings::HashT> {
        value_attr(&self.id, vocab)
    }
}

fn value_attr(v: &Value, vocab: &Vocab) -> Result<spacy_strings::HashT> {
    match v {
        Value::String(s) => Ok(vocab.strings.add(s)),
        Value::Number(n) => n
            .as_u64()
            .or_else(|| n.as_i64().and_then(|i| u64::try_from(i).ok()))
            .ok_or_else(|| Error::Component(format!(
                "span_ruler: int pattern value {v} does not fit the string-store hash space"
            ))),
        Value::Bool(b) => Ok(*b as u64),
        other => Err(Error::Component(format!(
            "span_ruler: pattern value {other} has no attr_t form (Python raises on span_id={other:?})"
        ))),
    }
}

/// Python repr() of a JSON scalar for the tuple-repr key.
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => py_str_repr(s),
        Value::Number(n) => n.to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// Python str repr with the default escapes (same quoting as repr()).
fn py_str_repr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// Factory/instance config (`SpanRuler.__init__`; factory defaults from
/// factories.py:263-287: spans_key="ruler", spans_filter=None,
/// annotate_ents=False, ents_filter=first_longest_spans_filter,
/// phrase_matcher_attr=None, validate=False, overwrite=True).
#[derive(Debug, Clone)]
pub struct SpanRulerConfig {
    pub name: String,
    pub spans_key: Option<String>,
    pub spans_filter: SpansFilter,
    pub annotate_ents: bool,
    pub ents_filter: SpansFilter,
    pub phrase_matcher_attr: PhraseAttr,
    pub validate: bool,
    pub overwrite: bool,
}

impl Default for SpanRulerConfig {
    fn default() -> SpanRulerConfig {
        SpanRulerConfig {
            name: "span_ruler".to_string(),
            spans_key: Some(DEFAULT_SPANS_KEY.to_string()),
            spans_filter: SpansFilter::None,
            annotate_ents: false,
            ents_filter: SpansFilter::FirstLongest,
            phrase_matcher_attr: PhraseAttr::None,
            validate: false,
            overwrite: true,
        }
    }
}

/// The rule-based span annotator.
pub struct SpanRuler {
    pub name: String,
    /// `self.key` — the doc.spans key (None saves nothing).
    pub spans_key: Option<String>,
    pub spans_filter: SpansFilter,
    pub annotate_ents: bool,
    pub ents_filter: SpansFilter,
    pub phrase_matcher_attr: PhraseAttr,
    pub validate: bool,
    /// `self.overwrite` (factory default TRUE).
    pub overwrite: bool,
    vocab: Arc<Vocab>,
    /// Tokenizer for phrase pattern docs (`nlp.pipe` analog).
    tokenizer: spacy_tokenizer::Tokenizer,
    matcher: Matcher,
    phrase_matcher: PhraseMatcher,
    /// `_patterns`: the raw pattern dicts, in add order.
    patterns: Vec<Value>,
    /// `_match_label_id_map`: repr-key hash → (label, id).
    match_label_id_map: HashMap<spacy_strings::HashT, LabelId>,
}

impl SpanRuler {
    /// `SpanRuler(nlp, name, ...)` with an explicit tokenizer (package
    /// loading tokenizes phrase patterns with the package tokenizer).
    pub fn with_tokenizer(
        vocab: Arc<Vocab>,
        config: SpanRulerConfig,
        tokenizer: spacy_tokenizer::Tokenizer,
    ) -> SpanRuler {
        let validate = config.validate;
        let attr = config.phrase_matcher_attr.clone();
        let matcher = Matcher::with_validate(vocab.clone(), validate);
        let phrase_matcher = phrase_matcher_for(&vocab, &attr, validate);
        SpanRuler {
            name: config.name,
            spans_key: config.spans_key,
            spans_filter: config.spans_filter,
            annotate_ents: config.annotate_ents,
            ents_filter: config.ents_filter,
            phrase_matcher_attr: attr,
            validate,
            overwrite: config.overwrite,
            vocab,
            tokenizer,
            matcher,
            phrase_matcher,
            patterns: Vec::new(),
            match_label_id_map: HashMap::new(),
        }
    }

    /// Factory construction from a package config section
    /// (`[components.<name>] factory = "span_ruler"`).
    pub fn from_config(
        name: &str,
        section: &str,
        config: &crate::Config,
        vocab: Arc<Vocab>,
        tokenizer: spacy_tokenizer::Tokenizer,
    ) -> Result<SpanRuler> {
        let mut cfg = SpanRulerConfig {
            name: name.to_string(),
            ..SpanRulerConfig::default()
        };
        match config.get(section, "spans_key") {
            None | Some(crate::ConfigValue::Null) => cfg.spans_key = None,
            Some(crate::ConfigValue::Str(s)) => cfg.spans_key = Some(s.clone()),
            Some(other) => {
                return Err(Error::BadConfig(format!(
                    "span_ruler spans_key must be null/string, got {other:?}"
                )))
            }
        }
        // spans_filter / ents_filter can be inline JSON objects or nested
        // sections ([components.<name>.spans_filter]) — confection lifts
        // sub-objects into their own sections, so consult both shapes.
        cfg.spans_filter = SpansFilter::from_json(filter_cfg(config, section, "spans_filter").as_ref())?;
        cfg.annotate_ents = config.get_bool_or(section, "annotate_ents", false);
        cfg.ents_filter = SpansFilter::from_json(filter_cfg(config, section, "ents_filter").as_ref())?;
        if let Some(v) = config.get(section, "phrase_matcher_attr") {
            cfg.phrase_matcher_attr = match v {
                crate::ConfigValue::Null => PhraseAttr::None,
                crate::ConfigValue::Str(s) => PhraseAttr::Str(s.clone()),
                crate::ConfigValue::Int(i) => PhraseAttr::Int(*i),
                other => {
                    return Err(Error::BadConfig(format!(
                        "span_ruler phrase_matcher_attr must be null/string/int, got {other:?}"
                    )))
                }
            };
        }
        cfg.validate = config.get_bool_or(section, "validate", false);
        cfg.overwrite = config.get_bool_or(section, "overwrite", true);
        Ok(SpanRuler::with_tokenizer(vocab, cfg, tokenizer))
    }

    /// Number of patterns (`__len__`).
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// `key` property.
    pub fn key(&self) -> Option<&str> {
        self.spans_key.as_deref()
    }

    /// `labels`: sorted unique pattern labels (string labels only; Python
    /// crashes on int labels, the port skips them).
    pub fn labels(&self) -> Vec<String> {
        let mut all: Vec<String> = self
            .patterns
            .iter()
            .filter_map(|p| p.get("label").and_then(|l| l.as_str()).map(|s| s.to_string()))
            .collect();
        all.sort();
        all.dedup();
        all
    }

    /// `ids`: sorted unique pattern ids (missing ids skipped).
    pub fn ids(&self) -> Vec<String> {
        let mut all: Vec<String> = self
            .patterns
            .iter()
            .filter_map(|p| p.get("id").and_then(|l| l.as_str()).map(|s| s.to_string()))
            .collect();
        all.sort();
        all.dedup();
        all
    }

    /// `patterns` (the raw dicts as loaded, in add order).
    pub fn pattern_dicts(&self) -> &[Value] {
        &self.patterns
    }

    /// `add_patterns` (322-368): list patterns → Matcher, string patterns →
    /// PhraseMatcher via the tokenizer; the matcher key is
    /// `repr((label, id))`.
    pub fn add_patterns(&mut self, patterns: &[Value]) -> Result<()> {
        for entry in patterns {
            let obj = entry
                .as_object()
                .ok_or_else(|| Error::BadModel("span_ruler pattern entry must be a dict".into()))?;
            let label = obj
                .get("label")
                .ok_or_else(|| Error::BadModel("span_ruler pattern entry missing 'label'".into()))?;
            let pattern = obj.get("pattern").ok_or_else(|| {
                Error::BadModel("span_ruler pattern entry missing 'pattern'".into())
            })?;
            // entry.get("id", "") — absent patterns get the empty string
            let id = obj.get("id").cloned().unwrap_or(Value::String(String::new()));
            let pair = LabelId {
                label: label.clone(),
                id,
            };
            let key = pair.key_hash(&self.vocab)?;
            match pattern {
                Value::String(text) => {
                    let doc = self.tokenizer.tokenize(text);
                    // PhraseMatcher keys are the repr strings
                    let key_str = pair.repr();
                    self.phrase_matcher.add(&key_str, &[doc])?;
                }
                Value::Array(_) => {
                    let tp = spacy_matcher::TokenPattern::from_json(pattern)?;
                    self.matcher.add(spacy_matcher::MatchKey::Str(pair.repr()), vec![tp])?;
                }
                _ => return Err(Error::BadModel(format!(
                    "[E097] Pattern type {pattern} is not supported (expected str or list)"
                ))),
            }
            self.match_label_id_map.insert(key, pair);
            self.patterns.push(entry.clone());
        }
        Ok(())
    }

    /// `clear` (370-386).
    pub fn clear(&mut self) {
        self.patterns = Vec::new();
        self.match_label_id_map = HashMap::new();
        self.matcher = Matcher::with_validate(self.vocab.clone(), self.validate);
        self.phrase_matcher = phrase_matcher_for(&self.vocab, &self.phrase_matcher_attr, self.validate);
    }

    /// `match` (227-246): matcher + phrase matcher emission, 0-length
    /// dropped, set-of-Span dedup, sorted by the Span tuple order
    /// (start_char, end_char, label, kb_id, span_id).
    pub fn find_matches(&self, doc: &Doc) -> Result<Vec<SpanData>> {
        let mut raw: Vec<Match> = self.matcher.call(doc)?;
        raw.extend(self.phrase_matcher.call(doc));
        // build the Span set: hash key (start_char, end_char, label,
        // kb_id=0, span_id) — token indices are monotone in char offsets
        let mut set: HashSet<(usize, usize, spacy_strings::HashT, spacy_strings::HashT, spacy_strings::HashT)> =
            HashSet::new();
        let mut spans: Vec<SpanData> = Vec::new();
        for m in raw {
            if m.start == m.end {
                continue;
            }
            let pair = self.match_label_id_map.get(&m.pattern).ok_or_else(|| {
                Error::Component(format!(
                    "span_ruler: match id {} not in _match_label_id_map",
                    m.pattern
                ))
            })?;
            let label = pair.label_hash(&self.vocab)?;
            let span_id = pair.span_id_hash(&self.vocab)?;
            let data = doc.make_span_data(m.start, m.end, label, 0, span_id);
            let key = (data.start_char, data.end_char, label, 0u64, span_id);
            if set.insert(key) {
                spans.push(data);
            }
        }
        // sorted(): (start_char, end_char, label, kb_id, span_id)
        spans.sort_by(|a, b| {
            (a.start_char, a.end_char, a.label, a.kb_id, a.id).cmp(&(
                b.start_char,
                b.end_char,
                b.label,
                b.kb_id,
                b.id,
            ))
        });
        Ok(spans)
    }

    /// `set_annotations` (248-268).
    pub fn set_annotations(&self, doc: &mut Doc, matches: Vec<SpanData>) -> Result<()> {
        // set doc.spans if spans_key is set
        if let Some(key) = &self.spans_key {
            let mut spans: Vec<SpanData> = Vec::new();
            if !self.overwrite {
                if let Some(group) = doc.span_group(key) {
                    spans.extend(group.spans.iter().cloned());
                }
            }
            spans.extend(apply_spans_filter(&self.spans_filter, &spans, matches.clone()));
            doc.set_span_group(
                key.clone(),
                spacy_core::SpanGroupsValue::Spans(spans),
            );
        }
        // set doc.ents if annotate_ents is set
        if self.annotate_ents {
            let mut spans: Vec<SpanData> = Vec::new();
            if !self.overwrite {
                spans.extend(
                    doc.ents()
                        .iter()
                        .map(|e| doc.make_span_data(e.start, e.end, e.label, 0, 0)),
                );
            }
            let spans = apply_ents_filter(&self.ents_filter, spans, matches);
            // doc.ents = sorted(spans); filter outputs are start-sorted, and
            // the prioritize_* filters return entities+new (kept order) —
            // sorted() by the Span tuple before assignment
            let mut sorted_spans = spans;
            sorted_spans.sort_by(|a, b| {
                (a.start, a.end, a.label, a.kb_id).cmp(&(b.start, b.end, b.label, b.kb_id))
            });
            let ents: Vec<(usize, usize, spacy_strings::HashT)> = sorted_spans
                .iter()
                .map(|s| (s.start, s.end, s.label))
                .collect();
            doc.set_ents(&ents);
        }
        Ok(())
    }

    /// `from_disk` (465-481): `<dir>/patterns` — JSONL content under the
    /// literal serializer key name (SpanRuler does NOT use EntityRuler's
    /// `.jsonl` suffix; the dumped file is `span_ruler/patterns`).
    pub fn from_disk(&mut self, path: &Path) -> Result<()> {
        let patterns_path = if path.join("patterns").exists() {
            path.join("patterns")
        } else {
            // defensive: the EntityRuler-style suffix (spaCy never writes it)
            path.join("patterns.jsonl")
        };
        if !patterns_path.exists() {
            // util.from_disk silently skips missing files (the deserializer
            // map only runs for existing keys)
            return Ok(());
        }
        let text = std::fs::read_to_string(&patterns_path)?;
        let mut patterns = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            patterns.push(serde_json::from_str::<Value>(line)?);
        }
        self.add_patterns(&patterns)
    }

    /// `to_disk` (483-496): `<dir>/patterns` (JSONL).
    pub fn to_disk(&self, path: &Path) -> Result<()> {
        std::fs::create_dir_all(path)?;
        let mut out = String::new();
        for p in &self.patterns {
            out.push_str(&serde_json::to_string(p)?);
            out.push('\n');
        }
        std::fs::write(path.join("patterns"), out)?;
        Ok(())
    }
}

/// The config value for a filter key: either the inline
/// `{"@misc": ...}` value under [components.<name>] or the lifted nested
/// section [components.<name>.<key>] (confection's section shape in saved
/// packages).
fn filter_cfg(config: &crate::Config, section: &str, key: &str) -> Option<Value> {
    if let Some(v) = config_json(config, section, key) {
        if !matches!(v, Value::Null) {
            return Some(v);
        }
    }
    let nested = format!("{section}.{key}");
    let misc = config.get_str_or(&nested, "@misc", "");
    if misc.is_empty() {
        None
    } else {
        Some(Value::String(misc))
    }
}

fn config_json(config: &crate::Config, section: &str, key: &str) -> Option<Value> {
    config.get(section, key).map(|v| match v {
        crate::ConfigValue::Bool(b) => Value::Bool(*b),
        crate::ConfigValue::Int(i) => Value::Number((*i).into()),
        crate::ConfigValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        crate::ConfigValue::Str(s) => Value::String(s.clone()),
        crate::ConfigValue::List(items) => Value::Array(
            items
                .iter()
                .map(|i| config_json_value(i))
                .collect(),
        ),
        crate::ConfigValue::Section(s) => Value::String(format!("${{{s}}}")),
        crate::ConfigValue::Null => Value::Null,
        crate::ConfigValue::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(k, v)| (k.clone(), config_json_value(v)))
                .collect(),
        ),
    })
}

fn config_json_value(v: &crate::ConfigValue) -> Value {
    match v {
        crate::ConfigValue::Bool(b) => Value::Bool(*b),
        crate::ConfigValue::Int(i) => Value::Number((*i).into()),
        crate::ConfigValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        crate::ConfigValue::Str(s) => Value::String(s.clone()),
        crate::ConfigValue::List(items) => {
            Value::Array(items.iter().map(config_json_value).collect())
        }
        crate::ConfigValue::Section(s) => Value::String(format!("${{{s}}}")),
        crate::ConfigValue::Null => Value::Null,
        crate::ConfigValue::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(k, v)| (k.clone(), config_json_value(v)))
                .collect(),
        ),
    }
}

/// spans_filter application (`set_annotations` line 256).
fn apply_spans_filter(filter: &SpansFilter, existing: &[SpanData], matches: Vec<SpanData>) -> Vec<SpanData> {
    match filter {
        SpansFilter::None => matches,
        // spans_filter(existing_spans, matches)
        SpansFilter::FirstLongest => {
            let mut chain = existing.to_vec();
            chain.extend(matches);
            crate::util::filter_spans(&chain)
        }
        SpansFilter::PrioritizeNewEnts => prioritize_new_ents_filter(existing, matches),
        SpansFilter::PrioritizeExistingEnts => prioritize_existing_ents_filter(existing, matches),
    }
}

/// ents_filter application (`set_annotations` line 264; the default
/// first_longest filter = filter_chain_spans over (existing, matches)).
fn apply_ents_filter(filter: &SpansFilter, existing: Vec<SpanData>, matches: Vec<SpanData>) -> Vec<SpanData> {
    match filter {
        SpansFilter::FirstLongest | SpansFilter::None => {
            let mut chain = existing;
            chain.extend(matches);
            crate::util::filter_spans(&chain)
        }
        SpansFilter::PrioritizeNewEnts => prioritize_new_ents_filter(&existing, matches),
        SpansFilter::PrioritizeExistingEnts => prioritize_existing_ents_filter(&existing, matches),
    }
}

/// span_ruler.py:36-60 `prioritize_new_ents_filter`.
fn prioritize_new_ents_filter(entities: &[SpanData], spans: Vec<SpanData>) -> Vec<SpanData> {
    let mut sorted_spans = spans;
    sorted_spans.sort_by(|a, b| {
        let la = (a.end - a.start) as i64;
        let lb = (b.end - b.start) as i64;
        lb.cmp(&la).then(b.start.cmp(&a.start))
    });
    let mut entities: Vec<SpanData> = entities.to_vec();
    let mut new_entities: Vec<SpanData> = Vec::new();
    let mut seen_tokens: HashSet<usize> = HashSet::new();
    for span in sorted_spans {
        let (start, end) = (span.start, span.end);
        if (start..end).all(|t| !seen_tokens.contains(&t)) {
            new_entities.push(span);
            entities.retain(|e| !(e.start < end && e.end > start));
            seen_tokens.extend(start..end);
        }
    }
    entities.extend(new_entities);
    entities
}

/// span_ruler.py:66-89 `prioritize_existing_ents_filter`.
fn prioritize_existing_ents_filter(entities: &[SpanData], spans: Vec<SpanData>) -> Vec<SpanData> {
    let mut sorted_spans = spans;
    sorted_spans.sort_by(|a, b| {
        let la = (a.end - a.start) as i64;
        let lb = (b.end - b.start) as i64;
        lb.cmp(&la).then(b.start.cmp(&a.start))
    });
    let entities: Vec<SpanData> = entities.to_vec();
    let mut new_entities: Vec<SpanData> = Vec::new();
    let mut seen_tokens: HashSet<usize> = HashSet::new();
    for ent in &entities {
        seen_tokens.extend(ent.start..ent.end);
    }
    for span in sorted_spans {
        let (start, end) = (span.start, span.end);
        if (start..end).all(|t| !seen_tokens.contains(&t)) {
            new_entities.push(span);
            seen_tokens.extend(start..end);
        }
    }
    let mut out = entities;
    out.extend(new_entities);
    out
}

/// The PhraseMatcher with the configured attr (`Matcher`/`PhraseMatcher`
/// constructors in `clear`; validate=False rebuilds keep the attr).
fn phrase_matcher_for(
    vocab: &Arc<Vocab>,
    attr: &PhraseAttr,
    validate: bool,
) -> PhraseMatcher {
    match attr {
        PhraseAttr::None => PhraseMatcher::with_attr(vocab.clone(), "ORTH", validate)
            .expect("ORTH phrase matcher"),
        PhraseAttr::Str(s) => PhraseMatcher::with_attr(vocab.clone(), s, validate)
            .expect("phrase matcher attr"),
        // int attrs route through the raw-attr constructor
        PhraseAttr::Int(i) => {
            PhraseMatcher::with_attr_id(vocab.clone(), *i as spacy_strings::HashT)
        }
    }
}

impl Pipe for SpanRuler {
    fn name(&self) -> &str {
        &self.name
    }

    /// `__call__` (211-225): match + set_annotations.
    fn process(&self, doc: &mut Doc) -> Result<()> {
        let matches = self.find_matches(doc)?;
        self.set_annotations(doc, matches)
    }
}

impl From<SpanRuler> for Component {
    fn from(s: SpanRuler) -> Component {
        Component::SpanRuler(s)
    }
}
