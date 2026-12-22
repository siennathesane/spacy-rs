//! Token-pattern representation, JSON parsing and validation.
//!
//! The typed form mirrors what Python keeps in `Matcher._patterns` (the raw
//! pattern dicts); compilation (`_preprocess_pattern`) happens in `matcher.rs`.
//! Validation mirrors `spacy/schemas.py::validate_token_pattern` (the pydantic
//! `TokenPatternSchema`, `validate=True` — the Matcher default): attribute
//! names are the schema fields' uppercase aliases, `_`-suffixed names are NOT
//! accepted, string attrs take strings or the string-operator dict, `IS_*` /
//! `LIKE_*` / `SPACY` take booleans, `LENGTH` takes ints/floats, `ENT_IOB`
//! takes the IOB literal, and `OP` takes `+ * ? !` or `{n} {n,m} {n,} {,m}`.

use crate::{Error, Result};
use serde_json::Value;

/// Attribute name inside a token spec: a string (resolved uppercased like
/// Python) or an int attr ID (`validate_token_pattern` converts int keys via
/// `NAMES[k]`; unknown IDs error at compile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttrName {
    Str(String),
    Int(u64),
}

impl AttrName {
    /// The uppercase string form used for schema checks (`"LOWER"`), or None
    /// for int keys.
    pub fn upper(&self) -> Option<String> {
        match self {
            AttrName::Str(s) => Some(s.to_uppercase()),
            AttrName::Int(_) => None,
        }
    }
}

impl std::fmt::Display for AttrName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AttrName::Str(s) => write!(f, "{s}"),
            AttrName::Int(i) => write!(f, "{i}"),
        }
    }
}

/// A spec value: scalars (string attr / bool / number), a list literal
/// (`IN`: [...] operands) or an operator dict (`{"IN": [...]}`, ...), with
/// object key order preserved (Python dicts iterate in insertion order).
#[derive(Debug, Clone, PartialEq)]
pub enum SpecValue {
    Str(String),
    Bool(bool),
    Int(i64),
    Float(f64),
    List(Vec<SpecValue>),
    /// Operator dict, entries in insertion order.
    Op(Vec<(String, SpecValue)>),
}

/// One token spec: attribute/value pairs (dict insertion order preserved).
/// `OP` and `_` are regular entries; Python skips them during attr/value
/// extraction and treats `_` as extension attributes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenSpec {
    pub attrs: Vec<(AttrName, SpecValue)>,
}

/// One pattern: a sequence of token specs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenPattern {
    pub specs: Vec<TokenSpec>,
}

impl TokenPattern {
    /// Parse a JSON token pattern (`[{"LOWER": "hello"}, ...]`). Parsing is
    /// permissive (shape only); validation is separate, matching Python's
    /// split between `Matcher.add` pre-checks, `validate_token_pattern`, and
    /// compile-time errors in `_get_attr_values`/`_get_operators`.
    pub fn from_json(v: &Value) -> Result<TokenPattern> {
        let arr = v.as_array().ok_or_else(|| Error::Json("pattern must be a list of token specs".into()))?;
        let mut specs = Vec::with_capacity(arr.len());
        for spec_v in arr {
            let obj = spec_v
                .as_object()
                .ok_or_else(|| Error::Json("token spec must be a dict".into()))?;
            let mut attrs = Vec::with_capacity(obj.len());
            for (k, val) in obj {
                // JSON object keys are strings; a decimal key mirrors Python's
                // int attr-ID form (converted via `NAMES[k]`).
                let name = match k.parse::<u64>() {
                    Ok(n) => AttrName::Int(n),
                    Err(_) => AttrName::Str(k.clone()),
                };
                attrs.push((name, spec_value_from_json(val)?));
            }
            specs.push(TokenSpec { attrs });
        }
        Ok(TokenPattern { specs })
    }

    /// Serialize back to JSON (`Matcher::to_json`).
    pub fn to_json(&self) -> Value {
        Value::Array(
            self.specs
                .iter()
                .map(|spec| {
                    let mut obj = serde_json::Map::new();
                    for (name, value) in &spec.attrs {
                        let key = match name {
                            AttrName::Str(s) => s.clone(),
                            AttrName::Int(i) => i.to_string(),
                        };
                        obj.insert(key, value.to_json());
                    }
                    Value::Object(obj)
                })
                .collect(),
        )
    }
}

fn spec_value_from_json(v: &Value) -> Result<SpecValue> {
    Ok(match v {
        Value::String(s) => SpecValue::Str(s.clone()),
        Value::Bool(b) => SpecValue::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                SpecValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                // values above i64::MAX (hash-sized ints) wrap like Python ints
                SpecValue::Int(u as i64)
            } else {
                SpecValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(spec_value_from_json(item)?);
            }
            SpecValue::List(out)
        }
        Value::Object(obj) => {
            let mut entries = Vec::with_capacity(obj.len());
            for (k, val) in obj {
                entries.push((k.clone(), spec_value_from_json(val)?));
            }
            SpecValue::Op(entries)
        }
        Value::Null => {
            return Err(Error::Json("None / null is not allowed in token patterns".into()))
        }
    })
}

impl SpecValue {
    /// Serialize back to JSON.
    pub fn to_json(&self) -> Value {
        match self {
            SpecValue::Str(s) => Value::String(s.clone()),
            SpecValue::Bool(b) => Value::Bool(*b),
            SpecValue::Int(i) => Value::Number((*i).into()),
            SpecValue::Float(f) => serde_json::Number::from_f64(*f)
                .map(Value::Number)
                .unwrap_or(Value::Null),
            SpecValue::List(items) => Value::Array(items.iter().map(|v| v.to_json()).collect()),
            SpecValue::Op(entries) => {
                let obj = entries
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_json()))
                    .collect::<serde_json::Map<String, Value>>();
                Value::Object(obj)
            }
        }
    }

    /// Operator-dict accessor (None for scalars/lists).
    pub fn as_op(&self) -> Option<&[(String, SpecValue)]> {
        match self {
            SpecValue::Op(entries) => Some(entries),
            _ => None,
        }
    }
}

/// List-literal accessor (the `IN: [...]` operand form).
pub fn list_items(value: &SpecValue) -> Option<&[SpecValue]> {
    match value {
        SpecValue::List(items) => Some(items),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Validation (port of schemas.py::validate_token_pattern / TokenPatternSchema)
// ---------------------------------------------------------------------------

/// Schema-accepted attribute names (the `TokenPattern` pydantic model's
/// fields, alias-generated to uppercase). Names outside this set are rejected
/// by `validate=True`; several (PREFIX, SUFFIX, LANG, ID, ...) are still
/// compilable with `validate=False`.
pub const SCHEMA_ATTRS: &[&str] = &[
    "ORTH", "TEXT", "LOWER", "POS", "TAG", "MORPH", "DEP", "LEMMA", "SHAPE",
    "ENT_TYPE", "ENT_IOB", "ENT_ID", "ENT_KB_ID", "NORM", "LENGTH", "SPACY",
    "IS_ALPHA", "IS_ASCII", "IS_DIGIT", "IS_LOWER", "IS_UPPER", "IS_TITLE",
    "IS_PUNCT", "IS_SPACE", "IS_BRACKET", "IS_QUOTE", "IS_LEFT_PUNCT",
    "IS_RIGHT_PUNCT", "IS_CURRENCY", "IS_STOP", "IS_SENT_START", "SENT_START",
    "LIKE_NUM", "LIKE_URL", "LIKE_EMAIL", "OP", "_",
];

/// Attributes whose values are plain strings (schema `StringValue`).
const STRING_ATTRS: &[&str] = &[
    "ORTH", "TEXT", "LOWER", "POS", "TAG", "MORPH", "DEP", "LEMMA", "SHAPE",
    "ENT_TYPE", "ENT_ID", "ENT_KB_ID", "NORM",
];

/// Attributes whose values are booleans (schema `StrictBool`).
const BOOL_ATTRS: &[&str] = &[
    "SPACY", "IS_ALPHA", "IS_ASCII", "IS_DIGIT", "IS_LOWER", "IS_UPPER",
    "IS_TITLE", "IS_PUNCT", "IS_SPACE", "IS_BRACKET", "IS_QUOTE",
    "IS_LEFT_PUNCT", "IS_RIGHT_PUNCT", "IS_CURRENCY", "IS_STOP",
    "IS_SENT_START", "SENT_START", "LIKE_NUM", "LIKE_URL", "LIKE_EMAIL",
];

/// String-value operators (schema `TokenPatternString`).
const STRING_OPS: &[&str] = &[
    "REGEX", "IN", "NOT_IN", "IS_SUBSET", "IS_SUPERSET", "INTERSECTS",
    "FUZZY", "FUZZY1", "FUZZY2", "FUZZY3", "FUZZY4", "FUZZY5", "FUZZY6",
    "FUZZY7", "FUZZY8", "FUZZY9",
];

/// `validate_token_pattern`: validate one pattern (list of specs). Port of
/// the pydantic model walk with `extra="forbid"`.
pub fn validate_token_pattern(pattern: &TokenPattern, key: &str, index: usize) -> Result<()> {
    if pattern.specs.is_empty() {
        return Err(Error::PatternValidation {
            key: key.to_string(),
            index,
            reason: "pattern must have at least one token spec".into(),
        });
    }
    for spec in &pattern.specs {
        for (name, value) in &spec.attrs {
            let upper = match name.upper() {
                Some(u) => u,
                None => {
                    // int keys are converted via NAMES[k]; only out-of-range
                    // IDs fail the schema
                    let AttrName::Int(n) = name else { unreachable!() };
                    if (*n as usize) < crate::attrs::IDS.len() {
                        continue;
                    }
                    return Err(Error::PatternValidation {
                        key: key.to_string(),
                        index,
                        reason: format!("Extra inputs are not permitted (attr id {n})"),
                    });
                }
            };
            if !SCHEMA_ATTRS.contains(&upper.as_str()) {
                return Err(Error::PatternValidation {
                    key: key.to_string(),
                    index,
                    reason: format!("Extra inputs are not permitted ({upper})"),
                });
            }
            if upper == "OP" {
                validate_op(value, key, index)?;
                continue;
            }
            if upper == "_" {
                // schema accepts underscore extension dicts; the Rust port
                // rejects them at compile time (no Doc extensions).
                continue;
            }
            if upper == "ENT_IOB" {
                // IobValue literal: "", "I", "O", "B", 0, 1, 2, 3
                match value {
                    SpecValue::Str(s) if matches!(s.as_str(), "" | "I" | "O" | "B") => {}
                    SpecValue::Int(i) if (0..=3).contains(i) => {}
                    _ => {
                        return Err(Error::PatternValidation {
                            key: key.to_string(),
                            index,
                            reason: format!("invalid ENT_IOB value: {value:?}"),
                        })
                    }
                }
                continue;
            }
            if BOOL_ATTRS.contains(&upper.as_str()) {
                if !matches!(value, SpecValue::Bool(_)) {
                    return Err(Error::PatternValidation {
                        key: key.to_string(),
                        index,
                        reason: format!("{upper} must be a bool"),
                    });
                }
                continue;
            }
            if upper == "LENGTH" {
                match value {
                    SpecValue::Int(_) | SpecValue::Float(_) => {}
                    SpecValue::Op(entries) => validate_number_op_dict(entries, key, index)?,
                    _ => {
                        return Err(Error::PatternValidation {
                            key: key.to_string(),
                            index,
                            reason: "LENGTH must be an int or operator dict".into(),
                        })
                    }
                }
                continue;
            }
            if STRING_ATTRS.contains(&upper.as_str()) {
                match value {
                    SpecValue::Str(_) => {}
                    SpecValue::Op(entries) => validate_string_op_dict(entries, key, index, false)?,
                    _ => {
                        return Err(Error::PatternValidation {
                            key: key.to_string(),
                            index,
                            reason: format!("{upper} must be a string or operator dict"),
                        })
                    }
                }
                continue;
            }
            return Err(Error::PatternValidation {
                key: key.to_string(),
                index,
                reason: format!("Extra inputs are not permitted ({upper})"),
            });
        }
    }
    Ok(())
}

fn validate_op(value: &SpecValue, key: &str, index: usize) -> Result<()> {
    let SpecValue::Str(op) = value else {
        return Err(Error::PatternValidation {
            key: key.to_string(),
            index,
            reason: "OP must be a string".into(),
        });
    };
    if ["+", "*", "?", "!"].contains(&op.as_str()) {
        return Ok(());
    }
    // ^(\{\d+\}|\{\d+,\d*\}|\{\d*,\d+\})$
    let inner = op
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| Error::PatternValidation {
            key: key.to_string(),
            index,
            reason: format!("invalid OP: {op:?}"),
        })?;
    let ok = match inner.split_once(',') {
        None => !inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()),
        Some((n, m)) => {
            let n_ok = !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit());
            let m_ok = !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit());
            (n_ok && m_ok) || (n_ok && m.is_empty()) || (n.is_empty() && m_ok)
        }
    };
    if ok {
        Ok(())
    } else {
        Err(Error::PatternValidation {
            key: key.to_string(),
            index,
            reason: format!("invalid OP: {op:?}"),
        })
    }
}

/// `TokenPatternString`: REGEX (str or nested), IN/NOT_IN/IS_SUBSET/
/// IS_SUPERSET/INTERSECTS (list of str), FUZZY..FUZZY9 (str or nested).
/// Unknown keys are forbidden (extra="forbid"); null values are forbidden.
pub(crate) fn validate_string_op_dict(
    entries: &[(String, SpecValue)],
    key: &str,
    index: usize,
    nested: bool,
) -> Result<()> {
    for (op, value) in entries {
        let upper = op.to_uppercase();
        if upper == "REGEX" {
            match value {
                SpecValue::Str(_) => {}
                SpecValue::Op(inner) if !nested => {
                    validate_string_op_dict(inner, key, index, true)?
                }
                _ => {
                    return Err(Error::PatternValidation {
                        key: key.to_string(),
                        index,
                        reason: "REGEX must be a string (or nested dict at top level)".into(),
                    })
                }
            }
        } else if is_fuzzy_op(&upper) || STRING_OPS.contains(&upper.as_str())
        {
            if matches!(upper.as_str(), "IN" | "NOT_IN" | "IS_SUBSET" | "IS_SUPERSET" | "INTERSECTS") {
                match value {
                    SpecValue::List(items) => {
                        for item in items {
                            if !matches!(item, SpecValue::Str(_)) {
                                return Err(Error::PatternValidation {
                                    key: key.to_string(),
                                    index,
                                    reason: format!("{upper} must contain strings"),
                                });
                            }
                        }
                    }
                    _ => {
                        return Err(Error::PatternValidation {
                            key: key.to_string(),
                            index,
                            reason: format!("{upper} must be a list"),
                        })
                    }
                }
            } else {
                // FUZZY family: string or nested operator dict
                match value {
                    SpecValue::Str(_) => {}
                    SpecValue::Op(inner) => validate_string_op_dict(inner, key, index, true)?,
                    _ => {
                        return Err(Error::PatternValidation {
                            key: key.to_string(),
                            index,
                            reason: format!("{upper} must be a string or nested operator dict"),
                        })
                    }
                }
            }
        } else {
            return Err(Error::PatternValidation {
                key: key.to_string(),
                index,
                reason: format!("Extra inputs are not permitted ({op})"),
            });
        }
    }
    Ok(())
}

/// The FUZZY operator family: `FUZZY` + `FUZZY1`..`FUZZY9` (the schema and
/// `predicate_types` both exclude FUZZY0 and multi-digit forms).
pub(crate) fn is_fuzzy_op(upper: &str) -> bool {
    upper == "FUZZY"
        || (upper.len() == 6
            && upper.starts_with("FUZZY")
            && upper.as_bytes()[5].is_ascii_digit()
            && upper.as_bytes()[5] != b'0')
}

/// `TokenPatternNumber`: REGEX (str), IN-family (list of ints), == != >= <= > <
/// (int/float).
pub(crate) fn validate_number_op_dict(entries: &[(String, SpecValue)], key: &str, index: usize) -> Result<()> {
    for (op, value) in entries {
        let upper = op.to_uppercase();
        if upper == "REGEX" {
            if !matches!(value, SpecValue::Str(_)) {
                return Err(Error::PatternValidation {
                    key: key.to_string(),
                    index,
                    reason: "LENGTH REGEX must be a string".into(),
                });
            }
        } else if matches!(upper.as_str(), "IN" | "NOT_IN" | "IS_SUBSET" | "IS_SUPERSET" | "INTERSECTS") {
            match value {
                SpecValue::List(items) => {
                    for item in items {
                        if !matches!(item, SpecValue::Int(_)) {
                            return Err(Error::PatternValidation {
                                key: key.to_string(),
                                index,
                                reason: format!("{upper} must contain ints"),
                            });
                        }
                    }
                }
                _ => {
                    return Err(Error::PatternValidation {
                        key: key.to_string(),
                        index,
                        reason: format!("{upper} must be a list"),
                    })
                }
            }
        } else if matches!(upper.as_str(), "==" | "!=" | ">=" | "<=" | ">" | "<") {
            if !matches!(value, SpecValue::Int(_) | SpecValue::Float(_)) {
                return Err(Error::PatternValidation {
                    key: key.to_string(),
                    index,
                    reason: format!("{upper} must be numeric"),
                });
            }
        } else {
            return Err(Error::PatternValidation {
                key: key.to_string(),
                index,
                reason: format!("Extra inputs are not permitted ({op})"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_and_validate_ok() {
        let p = TokenPattern::from_json(&json!([
            {"LOWER": {"IN": ["hello", "hi"]}, "OP": "+"},
            {"IS_TITLE": true, "LENGTH": {">": 3}},
            {"ENT_IOB": "B"},
            {}
        ]))
        .unwrap();
        validate_token_pattern(&p, "K", 0).unwrap();
        assert_eq!(p.specs.len(), 4);
        // round trip
        let rt = TokenPattern::from_json(&p.to_json()).unwrap();
        assert_eq!(rt, p);
    }

    #[test]
    fn rejected_inputs() {
        // _ suffix names are not schema attrs in v3.8.21
        let p = TokenPattern::from_json(&json!([{"LOWER_": "hello"}])).unwrap();
        assert!(validate_token_pattern(&p, "K", 0).is_err());
        // bool on a string attr
        let p = TokenPattern::from_json(&json!([{"LOWER": true}])).unwrap();
        assert!(validate_token_pattern(&p, "K", 0).is_err());
        // int on a bool attr (StrictBool)
        let p = TokenPattern::from_json(&json!([{"IS_ALPHA": 1}])).unwrap();
        assert!(validate_token_pattern(&p, "K", 0).is_err());
        // bad OP spellings
        for op in ["1", "**", "{x}", "{3,x}", "{", "{5,3}x", "{}", "{3,,4}"] {
            let p = TokenPattern::from_json(&json!([{"ORTH": "a", "OP": op}])).unwrap();
            assert!(validate_token_pattern(&p, "K", 0).is_err(), "op {op}");
        }
        // {5,3} passes the schema shape check (digits) — error surfaces at
        // compile time (E011), like Python
        let p = TokenPattern::from_json(&json!([{"ORTH": "a", "OP": "{5,3}"}])).unwrap();
        validate_token_pattern(&p, "K", 0).unwrap();
        // unknown op key in value dict
        let p = TokenPattern::from_json(&json!([{"LOWER": {"STARTSWITH": "h"}}])).unwrap();
        assert!(validate_token_pattern(&p, "K", 0).is_err());
        // valid ops
        for op in ["{2}", "{2,4}", "{2,}", "{,4}", "+", "*", "?", "!"] {
            let p = TokenPattern::from_json(&json!([{"ORTH": "a", "OP": op}])).unwrap();
            validate_token_pattern(&p, "K", 0).unwrap();
        }
    }
}
