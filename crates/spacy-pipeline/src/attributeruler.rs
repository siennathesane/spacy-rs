//! Port of `spacy/pipeline/attributeruler.py` (inference): patterns/attrs
//! from `attribute_ruler/patterns` (msgpack list of {patterns, attrs,
//! index}), match + set annotations.
//!
//! The Matcher used at inference here is a faithful subset of
//! `spacy/matcher` for the pattern shapes en_core_web_sm ships: token-level
//! attrs (TAG, LOWER, DEP, POS, LEMMA, ORTH as exact strings, IS_SPACE as
//! bool) with the value operators `IN`, `NOT_IN`, `REGEX`, and 1-2 token
//! sequences with multiple alternatives per rule. No quantifier ops
//! (`OP`), no PhraseMatcher, no extension attrs — none occur in the sm
//! package; a fuller Matcher port belongs with the syntax crate.
//!
//! Semantics ported exactly:
//! - match_id per rule = hash of the decimal rule ordinal
//!   (`strings.add(str(len(attrs)))`)
//! - matches sorted by (attr_id, match_id, start, end) — attr_id is
//!   `int(strings[match_id])`; since match_id is constant per rule and
//!   attr_ids are distinct, sorting by (rule ordinal, start, end) is
//!   equivalent
//! - later applications overwrite earlier ones
//! - `index` selects the token inside the matched span (may be negative)

use crate::morph::canonicalize_morph;
use crate::{Component, Doc, Error, Pipe, Result};
use crate::msgpack::MsgValue;

/// One predicate on a token attribute: exact value / set membership /
/// regex / boolean (booleans only occur for IS_SPACE, handled directly).
#[derive(Debug, Clone)]
pub enum MatchValue {
    Exact(String),
    In(Vec<String>),
    NotIn(Vec<String>),
    Regex(fancy_regex::Regex),
}

impl MatchValue {
    fn matches(&self, value: Option<&str>) -> bool {
        match self {
            MatchValue::Exact(v) => value == Some(v.as_str()),
            MatchValue::In(vs) => match value {
                Some(val) => vs.iter().any(|v| v == val),
                None => false,
            },
            MatchValue::NotIn(vs) => match value {
                Some(val) => !vs.iter().any(|v| v == val),
                None => false,
            },
            MatchValue::Regex(re) => match value {
                Some(val) => re.is_match(val).unwrap_or(false),
                None => false,
            },
        }
    }
}

/// A predicate on one token attribute.
#[derive(Debug, Clone)]
pub enum MatchAttr {
    Tag(MatchValue),
    Lower(MatchValue),
    Dep(MatchValue),
    Pos(MatchValue),
    Lemma(MatchValue),
    Orth(MatchValue),
    IsSpace(bool),
}

impl MatchAttr {
    fn matches(&self, t: &TokenAttrs<'_>) -> bool {
        match self {
            MatchAttr::Tag(v) => v.matches(t.tag),
            MatchAttr::Lower(v) => v.matches(t.lower),
            MatchAttr::Dep(v) => v.matches(t.dep),
            MatchAttr::Pos(v) => v.matches(t.pos),
            MatchAttr::Lemma(v) => v.matches(t.lemma),
            MatchAttr::Orth(v) => v.matches(t.orth),
            MatchAttr::IsSpace(b) => *b == t.is_space,
        }
    }
}

/// A single token pattern: all attrs must match (AND).
#[derive(Debug, Clone)]
pub struct TokenPattern {
    pub attrs: Vec<MatchAttr>,
}

/// One rule: alternatives (each a token sequence), attrs to set, and the
/// index of the token within the span to modify.
#[derive(Debug, Clone)]
pub struct ArRule {
    pub alternatives: Vec<Vec<TokenPattern>>,
    pub attrs: Vec<(SetAttr, String)>,
    pub index: i64,
}

/// Attributes the ruler can set on a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetAttr {
    Pos,
    Tag,
    Lemma,
    Morph,
    Dep,
}

/// Per-token string view used for matching (unset attrs are None; matching
/// against a missing value fails, mirroring unset hash 0 lookups).
#[derive(Debug, Clone, Default)]
pub struct TokenAttrs<'a> {
    pub tag: Option<&'a str>,
    pub lower: Option<&'a str>,
    pub dep: Option<&'a str>,
    pub pos: Option<&'a str>,
    pub lemma: Option<&'a str>,
    pub orth: Option<&'a str>,
    pub is_space: bool,
}

#[derive(Debug, Clone, Default)]
pub struct AttributeRuler {
    pub name: String,
    pub rules: Vec<ArRule>,
}

impl AttributeRuler {
    pub fn new(name: &str) -> AttributeRuler {
        AttributeRuler {
            name: name.to_string(),
            rules: Vec::new(),
        }
    }

    /// `from_disk`: parse `attribute_ruler/patterns` msgpack. Each entry is
    /// {"patterns": [[{attr: value}...], ...], "attrs": {...}, "index": int}.
    pub fn from_msgpack(name: &str, v: &MsgValue) -> Result<AttributeRuler> {
        let entries = v
            .as_array()
            .ok_or_else(|| Error::BadModel("attribute_ruler patterns: must be a list".into()))?;
        let mut ruler = AttributeRuler::new(name);
        for entry in entries {
            let patterns = entry.get("patterns").ok_or_else(|| {
                Error::BadModel("attribute_ruler patterns: missing 'patterns'".into())
            })?;
            let mut alternatives = Vec::new();
            for alt in patterns
                .as_array()
                .ok_or_else(|| Error::BadModel("attribute_ruler: patterns must be a list".into()))?
            {
                let mut seq = Vec::new();
                for tp in alt
                    .as_array()
                    .ok_or_else(|| Error::BadModel("attribute_ruler: pattern must be a list".into()))?
                {
                    seq.push(parse_token_pattern(tp)?);
                }
                alternatives.push(seq);
            }
            let attrs_dict = entry
                .get("attrs")
                .and_then(|a| a.as_map())
                .ok_or_else(|| Error::BadModel("attribute_ruler: missing 'attrs'".into()))?;
            let mut attrs = Vec::new();
            for (k, val) in attrs_dict {
                let key = k.as_str().ok_or_else(|| {
                    Error::BadModel("attribute_ruler: attr name must be a string".into())
                })?;
                let val = val.as_str().ok_or_else(|| {
                    Error::BadModel("attribute_ruler: attr value must be a string".into())
                })?;
                let set = match key {
                    "POS" => SetAttr::Pos,
                    "TAG" => SetAttr::Tag,
                    "LEMMA" => SetAttr::Lemma,
                    "MORPH" => SetAttr::Morph,
                    "DEP" => SetAttr::Dep,
                    other => {
                        return Err(Error::Unsupported(format!(
                            "attribute_ruler attr '{other}'"
                        )))
                    }
                };
                attrs.push((set, val.to_string()));
            }
            let index = entry
                .get("index")
                .and_then(|i| i.as_i64())
                .ok_or_else(|| Error::BadModel("attribute_ruler: missing 'index'".into()))?;
            ruler.rules.push(ArRule {
                alternatives,
                attrs,
                index,
            });
        }
        Ok(ruler)
    }

    pub fn from_bytes(name: &str, data: &[u8]) -> Result<AttributeRuler> {
        Self::from_msgpack(name, &crate::msgpack::decode(data)?)
    }

    /// Collect all matches: (rule ordinal, start, end) for every
    /// alternative occurrence, sorted the way Python's AttributeRuler does.
    pub fn find_matches(&self, tokens: &[TokenAttrs<'_>]) -> Vec<(usize, usize, usize)> {
        let mut matches = Vec::new();
        for (rule_idx, rule) in self.rules.iter().enumerate() {
            for alt in &rule.alternatives {
                let len = alt.len();
                if len == 0 || len > tokens.len() {
                    continue;
                }
                for start in 0..=(tokens.len() - len) {
                    if alt
                        .iter()
                        .enumerate()
                        .all(|(j, pat)| pat.attrs.iter().all(|a| a.matches(&tokens[start + j])))
                    {
                        matches.push((rule_idx, start, start + len));
                    }
                }
            }
        }
        matches.sort_unstable();
        matches
    }

    /// `set_annotations`: apply matches in sorted order to a doc. Token
    /// views are derived by the caller (see `token_attrs`).
    pub fn apply(&self, doc: &mut Doc, matches: &[(usize, usize, usize)]) -> Result<()> {
        for (rule_idx, start, end) in matches {
            let rule = &self.rules[*rule_idx];
            // Span index (may be negative: count from the end)
            let span_len = end - start;
            let pos_in_span = if rule.index >= 0 {
                rule.index as usize
            } else {
                (span_len as i64 + rule.index) as usize
            };
            if pos_in_span >= span_len {
                return Err(Error::Component(format!(
                    "attribute_ruler index {} out of range for span of length {}",
                    rule.index, span_len
                )));
            }
            let i = start + pos_in_span;
            for (attr, value) in &rule.attrs {
                match attr {
                    SetAttr::Pos => doc.pos[i] = doc.vocab.strings.add(value),
                    SetAttr::Tag => doc.tags[i] = doc.vocab.strings.add(value),
                    SetAttr::Lemma => doc.lemmas[i] = doc.vocab.strings.add(value),
                    SetAttr::Dep => doc.deps[i] = doc.vocab.strings.add(value),
                    SetAttr::Morph => {
                        let canonical = canonicalize_morph(value)?;
                        doc.morphs[i] = doc.vocab.strings.add(&canonical);
                    }
                }
            }
        }
        Ok(())
    }

    /// Build the per-token string view for a doc. LOWER comes from the
    /// lexeme cache (`Vocab.get_lexeme`, which derives lexemes like
    /// vocab.pyx); unset attrs resolve to None.
    pub fn token_attrs(doc: &Doc) -> Vec<TokenAttrs<'_>> {
        (0..doc.len())
            .map(|i| {
                let lex = doc.vocab.get_lexeme(doc.words[i]);
                TokenAttrs {
                    tag: attr_str(doc, doc.tags[i]),
                    lower: doc.vocab.strings.get(lex.lower),
                    dep: attr_str(doc, doc.deps[i]),
                    pos: attr_str(doc, doc.pos[i]),
                    lemma: attr_str(doc, doc.lemmas[i]),
                    orth: Some(doc.word(i)),
                    // IS_SPACE: token text is all whitespace (token.pyx),
                    // NOT the trailing-space flag (TokenC.spacy)
                    is_space: lex.flags.is_space,
                }
            })
            .collect()
    }
}

fn attr_str(doc: &Doc, hash: spacy_strings::HashT) -> Option<&str> {
    if hash == spacy_core::UNSET {
        None
    } else {
        doc.vocab.strings.get(hash)
    }
}

impl Pipe for AttributeRuler {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        let tokens = Self::token_attrs(doc);
        let matches = self.find_matches(&tokens);
        self.apply(doc, &matches)
    }
}

impl From<AttributeRuler> for Component {
    fn from(a: AttributeRuler) -> Component {
        Component::AttributeRuler(a)
    }
}

fn parse_token_pattern(tp: &MsgValue) -> Result<TokenPattern> {
    let dict = tp
        .as_map()
        .ok_or_else(|| Error::BadModel("attribute_ruler: token pattern must be a dict".into()))?;
    let mut attrs = Vec::new();
    for (k, v) in dict {
        let key = k
            .as_str()
            .ok_or_else(|| Error::BadModel("attribute_ruler: pattern attr must be a string".into()))?;
        if key == "OP" {
            return Err(Error::Unsupported(
                "attribute_ruler pattern OP quantifiers (not used by en_core_web_sm)".into(),
            ));
        }
        let attr = match key {
            "IS_SPACE" => MatchAttr::IsSpace(
                v.as_bool()
                    .ok_or_else(|| Error::BadModel("attribute_ruler: IS_SPACE must be bool".into()))?,
            ),
            "TAG" => MatchAttr::Tag(parse_match_value(v)?),
            "LOWER" => MatchAttr::Lower(parse_match_value(v)?),
            "DEP" => MatchAttr::Dep(parse_match_value(v)?),
            "POS" => MatchAttr::Pos(parse_match_value(v)?),
            "LEMMA" => MatchAttr::Lemma(parse_match_value(v)?),
            "ORTH" => MatchAttr::Orth(parse_match_value(v)?),
            other => {
                return Err(Error::Unsupported(format!(
                    "attribute_ruler pattern attr '{other}'"
                )))
            }
        };
        attrs.push(attr);
    }
    Ok(TokenPattern { attrs })
}

fn parse_match_value(v: &MsgValue) -> Result<MatchValue> {
    match v {
        MsgValue::Str(s) => Ok(MatchValue::Exact(s.clone())),
        // boolean values only occur for IS_SPACE, handled in
        // parse_token_pattern before reaching here
        MsgValue::Bool(_) => Err(Error::BadModel(
            "attribute_ruler: boolean pattern value outside IS_SPACE".into(),
        )),
        MsgValue::Map(_) => {
            if let Some(xs) = v.get("IN") {
                Ok(MatchValue::In(string_list(xs)?))
            } else if let Some(xs) = v.get("NOT_IN") {
                Ok(MatchValue::NotIn(string_list(xs)?))
            } else if let Some(rx) = v.get("REGEX") {
                let pat = rx
                    .as_str()
                    .ok_or_else(|| Error::BadModel("attribute_ruler: REGEX must be a string".into()))?;
                Ok(MatchValue::Regex(
                    fancy_regex::Regex::new(pat)
                        .map_err(|e| Error::BadModel(format!("attribute_ruler: bad REGEX: {e}")))?,
                ))
            } else {
                Err(Error::Unsupported(
                    "attribute_ruler pattern value operator".into(),
                ))
            }
        }
        _ => Err(Error::BadModel(
            "attribute_ruler: unsupported pattern value".into(),
        )),
    }
}

fn string_list(v: &MsgValue) -> Result<Vec<String>> {
    v.as_array()
        .ok_or_else(|| Error::BadModel("attribute_ruler: IN/NOT_IN must be a list".into()))?
        .iter()
        .map(|x| {
            x.as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| Error::BadModel("attribute_ruler: IN/NOT_IN entries must be strings".into()))
        })
        .collect()
}
