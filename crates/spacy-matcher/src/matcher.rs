//! The `Matcher`: token patterns with quantifier ops and value predicates.
//! Port of `spacy/matcher/matcher.pyx` (v3.8.21): `_preprocess_pattern`
//! (compile), `_get_operators` (OP expansion), `_get_attr_values` (value
//! resolution), `_get_extra_predicates` and the predicate classes
//! (`_SetPredicate`, `_RegexPredicate`, `_FuzzyPredicate`,
//! `_ComparisonPredicate`), and the `find_matches` / `transition_states` /
//! `finish_states` state machine with the `__call__` greedy filter.
//!
//! Match order parity: Python's order is determined by (a) the state list
//! order — surviving states first (in previous relative order), then the
//! RETRY-created states of the previous token, then one fresh start per
//! compiled pattern — (b) emission order inside `transition_states`
//! (MATCH_DOUBLE emits the shorter match first; MATCH_EXTEND emits before
//! extending), (c) `finish_states` order, and (d) dedup keeping the first
//! occurrence. The greedy filter appends filtered groups in first-appearance
//! key order after all unfiltered matches.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use spacy_core::{Doc, DocAttr, Span, Vocab};
use spacy_strings::HashT;

use crate::attrs::{ids, token_matcher_attr, IOB_STRINGS};
use crate::pattern::{
    list_items, validate_token_pattern, AttrName, SpecValue, TokenPattern, TokenSpec,
};
use crate::levenshtein::levenshtein_compare;
use crate::{Error, MatchKey, Result};

/// Quantifier codes (`matcher.pxd::quantifier_t`); FINAL_ID is implicit
/// (spec index == len(specs)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quant {
    Zero,
    ZeroOne,
    ZeroPlus,
    One,
}

/// Actions (`matcher.pxd::action_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Reject,
    Match,
    Advance,
    Retry,
    RetryExtend,
    RetryAdvance,
    MatchExtend,
    MatchReject,
    MatchDouble,
}

/// One value predicate (the `extra_predicates` of matcher.pyx).
#[derive(Debug, Clone)]
pub(crate) enum Predicate {
    /// `_RegexPredicate` (REGEX, incl. nested forms).
    Regex { attr: HashT, regexes: Vec<fancy_regex::Regex> },
    /// `_FuzzyPredicate` (FUZZY..FUZZY9 direct value).
    Fuzzy { attr: HashT, value: String, threshold: i32 },
    /// `_SetPredicate` (IN / NOT_IN / IS_SUBSET / IS_SUPERSET / INTERSECTS).
    Set { attr: HashT, op: SetOp, values: SetValues },
    /// `_ComparisonPredicate` (== != >= <= > <; numeric attributes only).
    Compare { attr: HashT, op: CmpOp, value: CmpValue },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SetOp {
    In,
    NotIn,
    IsSubset,
    IsSuperset,
    Intersects,
}

#[derive(Debug, Clone)]
pub(crate) enum SetValues {
    /// plain: `get_string_id` per element (str → hash, int → as-is)
    Hashes(Vec<HashT>),
    /// MORPH: values normalized through `vocab.morphology.add`
    Morph(Vec<HashT>),
    /// fuzzy flag set: strings compared with the edit budget
    Fuzzy(Vec<String>, i32),
    /// regex flag set: elements compiled
    Regexes(Vec<fancy_regex::Regex>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpOp {
    Eq,
    Neq,
    Geq,
    Leq,
    Gt,
    Lt,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum CmpValue {
    Int(i128),
    Float(f64),
}

/// A compiled token spec (the `TokenPatternC` array element).
#[derive(Debug, Clone)]
pub(crate) struct CompiledSpec {
    pub(crate) quantifier: Quant,
    /// (attr id, value) pairs — exact AND match.
    pub(crate) attrs: Vec<(HashT, HashT)>,
    pub(crate) predicates: Vec<Predicate>,
}

/// A compiled pattern: specs + the trailing FINAL node's entity id.
#[derive(Debug, Clone)]
pub(crate) struct CompiledPattern {
    pub(crate) specs: Vec<CompiledSpec>,
    pub(crate) entity_id: HashT,
}

/// Greedy post-filter (`greedy=` argument of `Matcher.add`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Greedy {
    First,
    Longest,
}

/// Callback seam for `on_match`. Python calls `on_match(matcher, doc, i,
/// matches)` over the post-filter match list; the Rust seam drops the matcher
/// argument (it would be a shared borrow of the caller) and keeps the rest.
pub type MatchCallback = Box<dyn Fn(&Doc, usize, &[Match])>;

/// One match: pattern (rule) id hash + token range `[start, end)`, as in the
/// Python `(match_id, start, end)` tuples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Match {
    pub pattern: HashT,
    pub start: usize,
    pub end: usize,
}

impl Match {
    /// `vocab.strings[match_id]` ("" when the hash has no string form).
    pub fn id_string(&self, vocab: &Vocab) -> String {
        vocab.strings.get(self.pattern).unwrap_or("").to_string()
    }

    /// The match id as i64 when it fits (int keys and small hashes).
    pub fn id_int(&self) -> Option<i64> {
        i64::try_from(self.pattern).ok()
    }
}

struct Rule {
    key: HashT,
    /// original patterns (Python keeps `_patterns[key] = [raw dicts]`)
    patterns: Vec<TokenPattern>,
    on_match: Option<MatchCallback>,
    filter: Option<Greedy>,
}

/// The `Matcher`.
pub struct Matcher {
    pub(crate) vocab: Arc<Vocab>,
    pub(crate) validate: bool,
    rules: Vec<Rule>,
    rule_index: HashMap<HashT, usize>,
    pub(crate) compiled: Vec<CompiledPattern>,
    /// attrs seen in direct (non-predicate) spec values across all `add`
    /// calls; drives the E155 annotation check (never cleared, even on
    /// `remove`, mirroring Python).
    pub(crate) seen_attrs: std::collections::HashSet<HashT>,
}

impl Matcher {
    /// `Matcher(vocab)` — `validate=True` is the Python default.
    pub fn new(vocab: Arc<Vocab>) -> Matcher {
        Self::with_validate(vocab, true)
    }

    pub fn with_validate(vocab: Arc<Vocab>, validate: bool) -> Matcher {
        Matcher {
            vocab,
            validate,
            rules: Vec::new(),
            rule_index: HashMap::new(),
            compiled: Vec::new(),
            seen_attrs: std::collections::HashSet::new(),
        }
    }

    pub fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// `Matcher.add(key, patterns)` without callback/greedy.
    pub fn add(&mut self, key: impl Into<MatchKey>, patterns: Vec<TokenPattern>) -> Result<()> {
        self.add_with(key, patterns, None, None)
    }

    /// `Matcher.add(key, patterns, on_match=..., greedy=...)`.
    pub fn add_with(
        &mut self,
        key: impl Into<MatchKey>,
        patterns: Vec<TokenPattern>,
        on_match: Option<MatchCallback>,
        greedy: Option<Greedy>,
    ) -> Result<()> {
        let key = key.into();
        if let Some(g) = greedy {
            if !matches!(g, Greedy::First | Greedy::Longest) {
                return Err(Error::BadGreedy(format!("{g:?}")));
            }
        }
        if patterns.iter().any(|p| p.specs.is_empty()) {
            return Err(Error::EmptyPattern(key.clone()));
        }
        // validate ALL patterns first (Python collects per-pattern errors and
        // raises before compiling anything)
        if self.validate {
            let key_str = format!("{key}");
            for (i, pattern) in patterns.iter().enumerate() {
                validate_token_pattern(pattern, &key_str, i)?;
            }
        }
        // compile all patterns, then commit (Python's incremental commit can
        // leave half-registered state on compile errors; the observable
        // behavior for valid input is identical)
        let key_hash = normalize_key(&self.vocab, key)?;
        let mut compiled = Vec::with_capacity(patterns.len());
        let mut seen = self.seen_attrs.clone();
        for pattern in &patterns {
            let (mut cp, attrs_seen) = self.compile_pattern(pattern)?;
            cp.entity_id = key_hash;
            seen.extend(attrs_seen);
            compiled.push(cp);
        }
        self.seen_attrs = seen;
        match self.rule_index.get(&key_hash) {
            Some(&idx) => {
                // existing key: patterns append, callback + filter replace
                let rule = &mut self.rules[idx];
                rule.patterns.extend(patterns);
                rule.on_match = on_match;
                rule.filter = greedy;
            }
            None => {
                self.rule_index.insert(key_hash, self.rules.len());
                self.rules.push(Rule {
                    key: key_hash,
                    patterns,
                    on_match,
                    filter: greedy,
                });
            }
        }
        self.compiled.extend(compiled);
        Ok(())
    }

    /// Add patterns from JSON (list of patterns, each a list of token specs).
    /// Convenience mirroring how Python users pass raw dicts; the JSON is
    /// parsed into the typed form and re-validated per this matcher's flag.
    pub fn add_json(&mut self, key: impl Into<MatchKey>, patterns_json: &Value) -> Result<()> {
        let arr = patterns_json
            .as_array()
            .ok_or_else(|| Error::Json("patterns must be a list of patterns".into()))?;
        let mut patterns = Vec::with_capacity(arr.len());
        for p in arr {
            patterns.push(TokenPattern::from_json(p)?);
        }
        self.add(key, patterns)
    }

    /// `Matcher.remove` (E175 when missing). Also erases the compiled
    /// patterns carrying the key.
    pub fn remove(&mut self, key: impl Into<MatchKey>) -> Result<()> {
        let key_hash = normalize_key(&self.vocab, key.into())?;
        let idx = match self.rule_index.get(&key_hash) {
            Some(&idx) => idx,
            None => return Err(Error::MissingKey(display_key(&key_hash, &self.vocab))),
        };
        self.rules.remove(idx);
        self.rebuild_rule_index();
        self.compiled.retain(|c| c.entity_id != key_hash);
        Ok(())
    }

    fn rebuild_rule_index(&mut self) {
        self.rule_index.clear();
        for (i, rule) in self.rules.iter().enumerate() {
            self.rule_index.insert(rule.key, i);
        }
    }

    /// Number of rules (`__len__`: rules, not individual patterns).
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// `has_key` / `__contains__`.
    pub fn has_key(&self, key: impl Into<MatchKey>) -> Result<bool> {
        let key_hash = normalize_key(&self.vocab, key.into())?;
        Ok(self.rule_index.contains_key(&key_hash))
    }

    /// `get(key)`: the rule's original patterns and greedy filter (callbacks
    /// are opaque and not exposed).
    pub fn get(&self, key: impl Into<MatchKey>) -> Result<Option<(&[TokenPattern], Option<Greedy>)>> {
        let key_hash = normalize_key(&self.vocab, key.into())?;
        Ok(self.rule_index.get(&key_hash).map(|&idx| {
            let rule = &self.rules[idx];
            (rule.patterns.as_slice(), rule.filter)
        }))
    }

    /// The on_match callback for a key (post-filter callback seam).
    pub fn on_match(&self, key: HashT) -> Option<&MatchCallback> {
        self.rule_index.get(&key).and_then(|&idx| self.rules[idx].on_match.as_ref())
    }

    /// Rule keys in insertion order (normalized hashes).
    pub fn keys(&self) -> Vec<HashT> {
        self.rules.iter().map(|r| r.key).collect()
    }

    /// `Matcher.__call__(doc)` — E155 annotation checks included.
    pub fn call(&self, doc: &Doc) -> Result<Vec<Match>> {
        self.call_inner(doc, 0, doc.len(), false)
    }

    /// `Matcher.__call__(doc, allow_missing=True)`.
    pub fn call_allow_missing(&self, doc: &Doc) -> Result<Vec<Match>> {
        self.call_inner(doc, 0, doc.len(), true)
    }

    /// `Matcher.__call__(span)` — matches relative to the span start, as in
    /// Python (as_spans offsets are not applied to tuple results).
    pub fn call_span(&self, span: &Span<'_>) -> Result<Vec<Match>> {
        let length = span.end - span.start;
        self.call_inner(span.doc, span.start, length, false)
    }

    fn call_inner(&self, doc: &Doc, offset: usize, length: usize, allow_missing: bool) -> Result<Vec<Match>> {
        // E155: every directly-seen annotation attr must be set on the doc
        if !allow_missing {
            for (attr, pipe) in [
                (ids::TAG(), "tagger"),
                (ids::POS(), "morphologizer or tagger+attribute_ruler"),
                (ids::MORPH(), "morphologizer or tagger+attribute_ruler"),
                (ids::LEMMA(), "lemmatizer"),
                (ids::DEP(), "parser"),
            ] {
                if self.seen_attrs.contains(&attr) && !has_annotation(doc, attr) {
                    return Err(Error::MissingAnnotation {
                        pipe,
                        attr: self.vocab.strings.get(attr).unwrap_or("").to_string(),
                    });
                }
            }
        }
        let mut matches: Vec<(HashT, usize, usize)> = if self.compiled.is_empty() || length == 0 {
            Vec::new()
        } else {
            find_matches(&self.compiled, doc, &self.vocab, offset, length)
        };
        // __call__ post-processing: per-key greedy filter
        let mut final_matches: Vec<(HashT, usize, usize)> = Vec::new();
        let mut pairs_by_id: Vec<(HashT, Vec<(usize, usize)>)> = Vec::new();
        let mut pair_ids: HashMap<HashT, usize> = HashMap::new();
        for (key, start, end) in matches.drain(..) {
            let filter = self.rule(&key).map(|r| r.filter).flatten();
            match filter {
                None => final_matches.push((key, start, end)),
                Some(_) => match pair_ids.get(&key) {
                    Some(&idx) => pairs_by_id[idx].1.push((start, end)),
                    None => {
                        pair_ids.insert(key, pairs_by_id.len());
                        pairs_by_id.push((key, vec![(start, end)]));
                    }
                },
            }
        }
        let mut matched = vec![false; length];
        for (key, mut pairs) in pairs_by_id {
            let filter = self.rule(&key).map(|r| r.filter).flatten();
            match filter {
                Some(Greedy::First) => {
                    // sorted(key=lambda x: (x[0], -x[1])) — start asc, end desc
                    pairs.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
                }
                Some(Greedy::Longest) => {
                    // sorted(key=lambda x: (x[1]-x[0], -x[0]), reverse=True)
                    // — length desc, start asc
                    pairs.sort_by(|a, b| {
                        (b.1 - b.0).cmp(&(a.1 - a.0)).then(a.0.cmp(&b.0))
                    });
                }
                None => unreachable!(),
            }
            for (start, end) in pairs {
                if matched[start..end].iter().any(|&m| m) {
                    continue;
                }
                final_matches.push((key, start, end));
                for m in &mut matched[start..end] {
                    *m = true;
                }
            }
        }
        // callbacks over the post-filter list
        let as_matches: Vec<Match> = final_matches
            .iter()
            .map(|&(pattern, start, end)| Match { pattern, start, end })
            .collect();
        for (i, (key, _, _)) in final_matches.iter().enumerate() {
            if let Some(cb) = self.on_match(*key) {
                cb(doc, i, &as_matches);
            }
        }
        Ok(as_matches)
    }

    fn rule(&self, key: &HashT) -> Option<&Rule> {
        self.rule_index.get(key).map(|&idx| &self.rules[idx])
    }

    /// `_preprocess_pattern` + `init_pattern`: expand OPs, resolve attr
    /// values, build predicates. Returns the compiled pattern and the attr
    /// ids seen in direct values.
    fn compile_pattern(&self, pattern: &TokenPattern) -> Result<(CompiledPattern, Vec<HashT>)> {
        let mut specs: Vec<CompiledSpec> = Vec::new();
        let mut seen = Vec::new();
        for (token_idx, spec) in pattern.specs.iter().enumerate() {
            // signifier for 'any token' (empty dict)
            if spec.attrs.is_empty() {
                specs.push(CompiledSpec {
                    quantifier: Quant::One,
                    attrs: vec![(ids::NULL_ATTR(), 0)],
                    predicates: Vec::new(),
                });
                continue;
            }
            for (name, _) in &spec.attrs {
                if name.upper().as_deref() == Some("_") {
                    return Err(Error::Unsupported(
                        "`_` extension attributes are not supported by the Rust port".into(),
                    ));
                }
            }
            let ops = get_operators(spec)?;
            let attr_values = self.get_attr_values(spec, &mut seen)?;
            let predicates = self.get_extra_predicates(spec)?;
            for op in ops {
                specs.push(CompiledSpec {
                    quantifier: op,
                    attrs: attr_values.clone(),
                    predicates: predicates.clone(),
                });
            }
            let _ = token_idx; // alignment bookkeeping in Python; unused here
        }
        Ok((CompiledPattern { specs, entity_id: 0 }, seen))
    }

    /// `_get_attr_values`: direct (attr, value) pairs, hashed via the string
    /// store. Also records seen attrs (direct values only).
    fn get_attr_values(&self, spec: &TokenSpec, seen: &mut Vec<HashT>) -> Result<Vec<(HashT, HashT)>> {
        let mut out = Vec::new();
        for (name, value) in &spec.attrs {
            let upper = name.upper();
            if upper.as_deref() == Some("OP") {
                continue;
            }
            if upper.as_deref() == Some("_") {
                continue;
            }
            let attr = match name {
                AttrName::Int(n) => *n,
                AttrName::Str(_) => {
                    let mut u = upper.unwrap();
                    if u == "TEXT" {
                        u = "ORTH".to_string();
                    }
                    if u == "IS_SENT_START" {
                        u = "SENT_START".to_string();
                    }
                    crate::attrs::attr_id(&u).ok_or_else(|| Error::UnknownAttr(u.clone()))?
                }
            };
            let value: HashT = match value {
                SpecValue::Str(s) => {
                    if attr == ids::ENT_IOB() {
                        if let Some(idx) = IOB_STRINGS.iter().position(|&iob| iob == s) {
                            idx as HashT
                        } else {
                            self.vocab.strings.add(s)
                        }
                    } else {
                        self.vocab.strings.add(s)
                    }
                }
                SpecValue::Bool(b) => HashT::from(*b),
                SpecValue::Int(i) => *i as u64, // Python int → attr_t (wraps)
                SpecValue::Op(_) => continue,   // predicates handled separately
                SpecValue::Float(_) | SpecValue::List(_) => {
                    return Err(Error::BadValue {
                        attr: name.to_string(),
                        vtype: "float/list".into(),
                    })
                }
            };
            seen.push(attr);
            out.push((attr, value));
        }
        Ok(out)
    }

    /// `_get_extra_predicates` (+ `_get_extra_predicates_dict`).
    fn get_extra_predicates(&self, spec: &TokenSpec) -> Result<Vec<Predicate>> {
        let mut out = Vec::new();
        for (name, value) in &spec.attrs {
            let upper = match name.upper() {
                Some(u) => u,
                None => continue, // int attr keys: no predicates in Python either
            };
            if upper == "OP" || upper == "_" {
                continue;
            }
            let attr = if upper == "TEXT" {
                ids::ORTH()
            } else if upper == "IS_SENT_START" {
                ids::SENT_START()
            } else {
                crate::attrs::attr_id(&upper).ok_or_else(|| Error::UnknownAttr(upper.clone()))?
            };
            if let SpecValue::Op(entries) = value {
                self.get_extra_predicates_dict(attr, entries, false, None, &mut out)?;
            }
        }
        Ok(out)
    }

    /// `_get_extra_predicates_dict`: iterate an operator dict, recursing into
    /// REGEX/FUZZY nested dicts with the flags set.
    #[allow(clippy::only_used_in_recursion)]
    fn get_extra_predicates_dict(
        &self,
        attr: HashT,
        entries: &[(String, SpecValue)],
        regex: bool,
        fuzzy: Option<i32>,
        out: &mut Vec<Predicate>,
    ) -> Result<()> {
        for (type_, value) in entries {
            let upper = type_.to_uppercase();
            match upper.as_str() {
                "REGEX" if matches!(value, SpecValue::Op(_)) => {
                    if let SpecValue::Op(inner) = value {
                        self.get_extra_predicates_dict(attr, inner, true, fuzzy, out)?;
                    }
                    continue;
                }
                t if crate::pattern::is_fuzzy_op(t) && matches!(value, SpecValue::Op(_)) => {
                    let fuzz = &t["FUZZY".len()..];
                    let fuzzy_val = if fuzz.is_empty() {
                        -1
                    } else {
                        fuzz.parse::<i32>().unwrap_or(-1)
                    };
                    if let SpecValue::Op(inner) = value {
                        self.get_extra_predicates_dict(attr, inner, regex, Some(fuzzy_val), out)?;
                    }
                    continue;
                }
                "REGEX" => {
                    let SpecValue::Str(pat) = value else {
                        return Err(Error::BadValue {
                            attr: "REGEX".into(),
                            vtype: "non-string".into(),
                        });
                    };
                    let re = fancy_regex::Regex::new(pat)
                        .map_err(|e| Error::BadRegex(format!("{pat:?}: {e}")))?;
                    out.push(Predicate::Regex { attr, regexes: vec![re] });
                }
                t if crate::pattern::is_fuzzy_op(t) => {
                    let SpecValue::Str(pat) = value else {
                        return Err(Error::BadValue {
                            attr: type_.clone(),
                            vtype: "non-string".into(),
                        });
                    };
                    let fuzz = &t["FUZZY".len()..];
                    let threshold = if fuzz.is_empty() {
                        -1
                    } else {
                        fuzz.parse::<i32>().unwrap_or(-1)
                    };
                    out.push(Predicate::Fuzzy { attr, value: pat.clone(), threshold });
                }
                "IN" | "NOT_IN" | "IS_SUBSET" | "IS_SUPERSET" | "INTERSECTS" => {
                    let op = match upper.as_str() {
                        "IN" => SetOp::In,
                        "NOT_IN" => SetOp::NotIn,
                        "IS_SUBSET" => SetOp::IsSubset,
                        "IS_SUPERSET" => SetOp::IsSuperset,
                        _ => SetOp::Intersects,
                    };
                    let items = list_items(value)
                        .ok_or_else(|| Error::BadValue { attr: type_.clone(), vtype: "non-list".into() })?;
                    let values = self.build_set_values(attr, items, regex, fuzzy)?;
                    out.push(Predicate::Set { attr, op, values });
                }
                "==" | "!=" | ">=" | "<=" | ">" | "<" => {
                    let op = match upper.as_str() {
                        "==" => CmpOp::Eq,
                        "!=" => CmpOp::Neq,
                        ">=" => CmpOp::Geq,
                        "<=" => CmpOp::Leq,
                        ">" => CmpOp::Gt,
                        _ => CmpOp::Lt,
                    };
                    let cv = match value {
                        SpecValue::Int(i) => CmpValue::Int(*i as i128),
                        SpecValue::Float(f) => CmpValue::Float(*f),
                        _ => {
                            return Err(Error::BadValue {
                                attr: type_.clone(),
                                vtype: "non-numeric".into(),
                            })
                        }
                    };
                    out.push(Predicate::Compare { attr, op, value: cv });
                }
                // W035: unrecognized predicate type is skipped with a warning
                _ => {}
            }
        }
        Ok(())
    }

    /// `_SetPredicate.__init__` value normalization.
    fn build_set_values(
        &self,
        attr: HashT,
        items: &[SpecValue],
        regex: bool,
        fuzzy: Option<i32>,
    ) -> Result<SetValues> {
        if attr == ids::MORPH() {
            return Ok(SetValues::Morph(
                items
                    .iter()
                    .map(|v| match v {
                        SpecValue::Str(s) => Ok(self.vocab.morphology.add(&self.vocab.strings, s)),
                        _ => Err(Error::BadValue {
                            attr: "MORPH".into(),
                            vtype: "non-string element".into(),
                        }),
                    })
                    .collect::<Result<Vec<_>>>()?,
            ));
        }
        if regex {
            let mut regexes = Vec::with_capacity(items.len());
            for v in items {
                let SpecValue::Str(s) = v else {
                    return Err(Error::BadValue { attr: "REGEX".into(), vtype: "non-string".into() });
                };
                regexes.push(
                    fancy_regex::Regex::new(s).map_err(|e| Error::BadRegex(format!("{s:?}: {e}")))?,
                );
            }
            return Ok(SetValues::Regexes(regexes));
        }
        if let Some(threshold) = fuzzy {
            let mut strings = Vec::with_capacity(items.len());
            for v in items {
                let SpecValue::Str(s) = v else {
                    return Err(Error::BadValue { attr: "FUZZY".into(), vtype: "non-string".into() });
                };
                strings.push(s.clone());
            }
            return Ok(SetValues::Fuzzy(strings, threshold));
        }
        Ok(SetValues::Hashes(
            items
                .iter()
                .map(|v| match v {
                    // get_string_id: str → hash (symbol-aware), int → as-is
                    SpecValue::Str(s) => Ok(spacy_strings::get_string_id(s)),
                    SpecValue::Int(i) => Ok(*i as u64),
                    _ => Err(Error::BadValue { attr: "IN".into(), vtype: "unsupported element".into() }),
                })
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    // -- IO --------------------------------------------------------------

    /// JSON round-trip of the matcher rules (patterns survive identically;
    /// callbacks are recorded as presence only — Python pickles them, which
    /// is not portable). Format:
    /// `{"validate": bool, "rules": [{"key": str|int, "greedy":
    /// "FIRST"|"LONGEST"|null, "on_match": bool, "patterns": [...]}]}`.
    pub fn to_json(&self) -> Result<String> {
        let mut rules = Vec::with_capacity(self.rules.len());
        for rule in &self.rules {
            let key = int_key_string(&self.vocab, rule.key);
            rules.push(serde_json::json!({
                "key": key,
                "greedy": rule.filter.map(|f| match f {
                    Greedy::First => "FIRST",
                    Greedy::Longest => "LONGEST",
                }),
                "on_match": rule.on_match.is_some(),
                "patterns": rule.patterns.iter().map(|p| p.to_json()).collect::<Vec<_>>(),
            }));
        }
        Ok(serde_json::json!({"validate": self.validate, "rules": rules}).to_string())
    }

    /// Load rules written by `to_json` into a fresh matcher.
    pub fn from_json_str(vocab: Arc<Vocab>, s: &str) -> Result<Matcher> {
        let v: Value = serde_json::from_str(s)?;
        let validate = v.get("validate").and_then(|b| b.as_bool()).unwrap_or(true);
        let mut matcher = Matcher::with_validate(vocab, validate);
        for rule in v.get("rules").and_then(|r| r.as_array()).unwrap_or(&Vec::new()) {
            let key = json_match_key(rule.get("key"))?;
            let patterns_json = rule.get("patterns").ok_or_else(|| Error::Json("rule missing patterns".into()))?;
            let greedy = match rule.get("greedy").and_then(|g| g.as_str()) {
                Some("FIRST") => Some(Greedy::First),
                Some("LONGEST") => Some(Greedy::Longest),
                _ => None,
            };
            let mut pats = Vec::new();
            for p in patterns_json
                .as_array()
                .ok_or_else(|| Error::Json("patterns must be a list".into()))?
            {
                pats.push(TokenPattern::from_json(p)?);
            }
            matcher.add_with(key, pats, None, greedy)?;
        }
        Ok(matcher)
    }
}

impl std::fmt::Debug for Matcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Matcher")
            .field("validate", &self.validate)
            .field("rules", &self.rules.len())
            .field("compiled", &self.compiled.len())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// key helpers
// ---------------------------------------------------------------------------

/// `_normalize_key`: strings interned via the string store (reserved symbol
/// names resolve to their symbol IDs, so the key `"NOUN"` == the key `92`),
/// ints pass through (must fit attr_t).
pub fn normalize_key(vocab: &Vocab, key: MatchKey) -> Result<HashT> {
    match key {
        MatchKey::Str(s) => Ok(vocab.strings.add(&s)),
        MatchKey::Int(i) => {
            if i < 0 {
                return Err(Error::KeyOutOfRange(i));
            }
            Ok(i as u64)
        }
    }
}

fn display_key(key_hash: &HashT, vocab: &Vocab) -> String {
    match vocab.strings.get(*key_hash) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => key_hash.to_string(),
    }
}

/// Render a normalized key: the string form when the hash resolves to a
/// string, otherwise the integer.
fn int_key_string(vocab: &Vocab, key: HashT) -> Value {
    match vocab.strings.get(key) {
        Some(s) if !s.is_empty() => Value::String(s.to_string()),
        _ => Value::Number(serde_json::Number::from(key)),
    }
}

fn json_match_key(v: Option<&Value>) -> Result<MatchKey> {
    match v {
        Some(Value::String(s)) => Ok(MatchKey::Str(s.clone())),
        Some(Value::Number(n)) => Ok(MatchKey::Int(
            n.as_i64().ok_or_else(|| Error::Json("key out of range".into()))?,
        )),
        _ => Err(Error::Json("rule missing key".into())),
    }
}

// ---------------------------------------------------------------------------
// OP expansion (`_get_operators`)
// ---------------------------------------------------------------------------

fn get_operators(spec: &TokenSpec) -> Result<Vec<Quant>> {
    let op_value = spec.attrs.iter().find_map(|(name, v)| {
        if name.upper().as_deref() == Some("OP") {
            Some(v)
        } else {
            None
        }
    });
    let Some(op_value) = op_value else {
        return Ok(vec![Quant::One]);
    };
    let SpecValue::Str(op) = op_value else {
        return Err(Error::BadOp(format!("{op_value:?}")));
    };
    match op.as_str() {
        "*" => Ok(vec![Quant::ZeroPlus]),
        "+" => Ok(vec![Quant::One, Quant::ZeroPlus]),
        "?" => Ok(vec![Quant::ZeroOne]),
        "1" => Ok(vec![Quant::One]),
        "!" => Ok(vec![Quant::Zero]),
        _ if op.starts_with('{') && op.ends_with('}') => {
            let inner = &op[1..op.len() - 1];
            let min_max = if inner.contains(',') {
                inner.to_string()
            } else {
                format!("{inner},{inner}")
            };
            let Some((n, m)) = min_max.split_once(',') else {
                return Err(Error::BadOp(op.clone()));
            };
            let n_dec = is_decimal(n);
            let m_dec = is_decimal(m);
            // (not n.isdecimal() and not m.isdecimal()) or (both and int(n) > int(m))
            if (!n_dec && !m_dec) || (n_dec && m_dec && parse_decimal(n) > parse_decimal(m)) {
                return Err(Error::BadOp(op.clone()));
            }
            let head_n = if n_dec { parse_decimal(n) } else { 0 }; // int(n or 0)
            let mut ops = vec![Quant::One; head_n];
            if m.is_empty() {
                // {n,} → ZERO_PLUS tail
                ops.push(Quant::ZeroPlus);
            } else {
                let tail = parse_decimal(m) - head_n;
                ops.extend(std::iter::repeat(Quant::ZeroOne).take(tail));
            }
            Ok(ops)
        }
        _ => Err(Error::BadOp(op.clone())),
    }
}

/// Python `str.isdecimal` (ASCII subset — the schema only admits ASCII
/// digits anyway).
fn is_decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

fn parse_decimal(s: &str) -> usize {
    s.parse().unwrap_or(0)
}

// ---------------------------------------------------------------------------
// the state machine (`find_matches` / `transition_states` / `finish_states`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PatternState {
    pat: usize,
    spec: usize,
    start: usize,
    length: usize,
}

/// `find_matches`: dedup on (id, start, end), keep first, skip 0-length.
fn find_matches(
    compiled: &[CompiledPattern],
    doc: &Doc,
    matcher_vocab: &Vocab,
    offset: usize,
    length: usize,
) -> Vec<(HashT, usize, usize)> {
    let mut states: Vec<PatternState> = Vec::new();
    let mut matches: Vec<(HashT, usize, usize)> = Vec::new();
    for i in 0..length {
        // one fresh start per compiled pattern, appended after the survivors
        for j in 0..compiled.len() {
            states.push(PatternState { pat: j, spec: 0, start: i, length: 0 });
        }
        transition_states(compiled, &mut states, &mut matches, doc, matcher_vocab, offset + i);
    }
    finish_states(compiled, &states, &mut matches);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (id, start, len) in matches {
        if len > 0 && seen.insert((id, start, len)) {
            out.push((id, start, start + len));
        }
    }
    out
}

fn transition_states(
    compiled: &[CompiledPattern],
    states: &mut Vec<PatternState>,
    matches: &mut Vec<(HashT, usize, usize)>,
    doc: &Doc,
    matcher_vocab: &Vocab,
    token: usize,
) {
    let mut q = 0usize;
    let mut new_states: Vec<PatternState> = Vec::new();
    for si in 0..states.len() {
        let state = states[si];
        let mut action = get_action(compiled, state, doc, matcher_vocab, token);
        if action == Action::Reject {
            continue;
        }
        // keep the state (it may still be overwritten by a later REJECT)
        states[q] = state;
        while matches!(action, Action::Retry | Action::RetryAdvance | Action::RetryExtend) {
            if action == Action::RetryExtend {
                new_states.push(PatternState {
                    pat: states[q].pat,
                    spec: states[q].spec,
                    start: state.start,
                    length: state.length + 1,
                });
            }
            if action == Action::RetryAdvance {
                new_states.push(PatternState {
                    pat: states[q].pat,
                    spec: states[q].spec + 1,
                    start: state.start,
                    length: state.length + 1,
                });
            }
            states[q].spec += 1;
            action = get_action(compiled, states[q], doc, matcher_vocab, token);
        }
        let ent_id = compiled[state.pat].entity_id;
        match action {
            Action::Reject => {} // state dropped (q not advanced)
            Action::Advance => {
                states[q].spec += 1;
                states[q].length += 1;
                q += 1;
            }
            Action::Match => {
                matches.push((ent_id, state.start, state.length + 1));
            }
            Action::MatchDouble => {
                if state.length > 0 {
                    matches.push((ent_id, state.start, state.length));
                }
                matches.push((ent_id, state.start, state.length + 1));
            }
            Action::MatchReject => {
                matches.push((ent_id, state.start, state.length));
            }
            Action::MatchExtend => {
                matches.push((ent_id, state.start, state.length));
                states[q].length += 1;
                q += 1;
            }
            Action::Retry | Action::RetryAdvance | Action::RetryExtend => unreachable!(),
        }
    }
    states.truncate(q);
    states.extend(new_states);
}

/// `finish_states`: states ending in zero-width patterns (trailing
/// `*`/`?` specs) emit their accumulated match without consuming a token.
fn finish_states(compiled: &[CompiledPattern], states: &[PatternState], matches: &mut Vec<(HashT, usize, usize)>) {
    for state in states {
        let cpat = &compiled[state.pat];
        let mut s = *state;
        loop {
            if s.spec >= cpat.specs.len() {
                break; // FINAL node: quantifier not in (ZERO_PLUS, ZERO_ONE)
            }
            let quant = cpat.specs[s.spec].quantifier;
            if quant != Quant::ZeroPlus && quant != Quant::ZeroOne {
                break;
            }
            let is_final = s.spec + 1 == cpat.specs.len();
            if is_final {
                matches.push((cpat.entity_id, s.start, s.length));
                break;
            }
            s.spec += 1;
        }
    }
}

/// `get_action` (+ `get_is_match`, `get_quantifier`, `get_is_final`).
fn get_action(compiled: &[CompiledPattern], state: PatternState, doc: &Doc, matcher_vocab: &Vocab, token: usize) -> Action {
    let cpat = &compiled[state.pat];
    if state.spec >= cpat.specs.len() {
        // the FINAL pseudo-spec (holds the entity id): quantifier dispatch
        // falls through every branch → REJECT
        return Action::Reject;
    }
    let spec = &cpat.specs[state.spec];
    // get_is_match: all predicates pass AND all attrs equal
    let mut is_match = true;
    for pred in &spec.predicates {
        if !predicate_matches(pred, doc, matcher_vocab, token) {
            is_match = false;
            break;
        }
    }
    if is_match {
        for (attr, value) in &spec.attrs {
            if token_matcher_attr(doc, token, *attr) != *value {
                is_match = false;
                break;
            }
        }
    }
    let quantifier = spec.quantifier;
    let is_final = state.spec + 1 == cpat.specs.len();
    let mut quantifier = quantifier;
    if quantifier == Quant::Zero {
        is_match = !is_match;
        quantifier = Quant::One;
    }
    match quantifier {
        Quant::One => {
            if is_match && is_final {
                Action::Match
            } else if is_match {
                Action::Advance
            } else {
                Action::Reject
            }
        }
        Quant::ZeroPlus => {
            if is_match && is_final {
                Action::MatchExtend
            } else if is_match {
                Action::RetryExtend
            } else if is_final {
                Action::MatchReject
            } else {
                Action::Retry
            }
        }
        Quant::ZeroOne => {
            if is_match && is_final {
                Action::MatchDouble
            } else if is_match {
                Action::RetryAdvance
            } else if is_final {
                Action::MatchReject
            } else {
                Action::Retry
            }
        }
        Quant::Zero => unreachable!(),
    }
}

/// Predicate evaluation (uncached — Python caches per token for speed only).
fn predicate_matches(pred: &Predicate, doc: &Doc, matcher_vocab: &Vocab, token: usize) -> bool {
    match pred {
        Predicate::Regex { attr, regexes } => {
            let h = token_matcher_attr(doc, token, *attr);
            let s = doc.vocab.strings.get(h).unwrap_or("");
            regexes.iter().any(|re| re.is_match(s).unwrap_or(false))
        }
        Predicate::Fuzzy { attr, value, threshold } => {
            let h = token_matcher_attr(doc, token, *attr);
            let s = doc.vocab.strings.get(h).unwrap_or("");
            if s == value {
                return true;
            }
            levenshtein_compare(s, value, *threshold)
        }
        Predicate::Set { attr, op, values } => {
            let raw = token_matcher_attr(doc, token, *attr);
            match op {
                SetOp::In | SetOp::NotIn => {
                    // token value is always an int here (attr_t); membership
                    // compares the raw value hash (for MORPH: the full
                    // canonical-morph hash — Python does not decompose for
                    // IN/NOT_IN, only for the set relations)
                    let result = match values {
                        SetValues::Hashes(hs) | SetValues::Morph(hs) => hs.contains(&raw),
                        SetValues::Fuzzy(strs, threshold) => {
                            let s = doc.vocab.strings.get(raw).unwrap_or("");
                            strs.iter().any(|v| levenshtein_compare(s, v, *threshold))
                        }
                        SetValues::Regexes(res) => {
                            let s = doc.vocab.strings.get(raw).unwrap_or("");
                            res.iter().any(|re| re.is_match(s).unwrap_or(false))
                        }
                    };
                    if *op == SetOp::In {
                        result
                    } else {
                        !result
                    }
                }
                SetOp::IsSubset | SetOp::IsSuperset | SetOp::Intersects => {
                    // MorphAnalysis.from_id(SELF.vocab, value): the Matcher's
                    // vocab owns the morphology table (stateful across adds)
                    let value_set: Option<Vec<HashT>> = if *attr == ids::MORPH() {
                        Some(morph_hashes(matcher_vocab, raw).unwrap_or_default())
                    } else {
                        Some(vec![raw])
                    };
                    let Some(value_set) = value_set else {
                        return false;
                    };
                    let vs: &[HashT] = match values {
                        SetValues::Hashes(hs) | SetValues::Morph(hs) => hs,
                        _ => return false,
                    };
                    match op {
                        SetOp::IsSubset => value_set.iter().all(|v| vs.contains(v)),
                        SetOp::IsSuperset => vs.iter().all(|v| value_set.contains(v)),
                        SetOp::Intersects => value_set.iter().any(|v| vs.contains(v)),
                        _ => unreachable!(),
                    }
                }
            }
        }
        Predicate::Compare { attr, op, value } => {
            let raw = token_matcher_attr(doc, token, *attr);
            let raw_i = raw as i128;
            let result = match (op, value) {
                (CmpOp::Eq, CmpValue::Int(i)) => raw_i == *i,
                (CmpOp::Eq, CmpValue::Float(f)) => raw as f64 == *f,
                (CmpOp::Neq, CmpValue::Int(i)) => raw_i != *i,
                (CmpOp::Neq, CmpValue::Float(f)) => raw as f64 != *f,
                (CmpOp::Geq, CmpValue::Int(i)) => raw_i >= *i,
                (CmpOp::Geq, CmpValue::Float(f)) => (raw as f64) >= *f,
                (CmpOp::Leq, CmpValue::Int(i)) => raw_i <= *i,
                (CmpOp::Leq, CmpValue::Float(f)) => (raw as f64) <= *f,
                (CmpOp::Gt, CmpValue::Int(i)) => raw_i > *i,
                (CmpOp::Gt, CmpValue::Float(f)) => (raw as f64) > *f,
                (CmpOp::Lt, CmpValue::Int(i)) => raw_i < *i,
                (CmpOp::Lt, CmpValue::Float(f)) => (raw as f64) < *f,
            };
            result
        }
    }
}

/// Decompose a token's morph hash into per-feature hashes (the
/// `MorphAnalysis.from_id(...)` iteration in `_SetPredicate.__call__`).
fn morph_hashes(matcher_vocab: &Vocab, morph: HashT) -> Option<Vec<HashT>> {
    let full = matcher_vocab.morphology.get(morph, &matcher_vocab.strings);
    if full.is_empty() {
        return Some(Vec::new());
    }
    Some(
        full.split('|')
            .filter(|feat| !feat.is_empty() && *feat != "_")
            .map(|feat| spacy_strings::get_string_id(feat))
            .collect(),
    )
}

/// `Doc.has_annotation(attr)` for the matcher-checked attrs (require_complete
/// defaults to False in Python → any token set).
fn has_annotation(doc: &Doc, attr: HashT) -> bool {
    let doc_attr = if attr == ids::TAG() {
        DocAttr::Tag
    } else if attr == ids::POS() {
        DocAttr::Pos
    } else if attr == ids::MORPH() {
        DocAttr::Morph
    } else if attr == ids::LEMMA() {
        DocAttr::Lemma
    } else if attr == ids::DEP() {
        DocAttr::Dep
    } else {
        return true;
    };
    doc.has_annotation(doc_attr, false)
}
