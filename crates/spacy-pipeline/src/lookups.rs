//! Parsers for the msgpack lookups files in a model package:
//! `vocab/lookups.bin` (tables like lexeme_norm) and
//! `lemmatizer/lookups/lookups.bin` (lemma_rules / lemma_exc / lemma_index).
//! Port of `spacy/lookups.py` serialization: `Lookups.to_bytes` is
//! msgpack of {table_name: dict}; `Table` keys are hashed string ids via
//! `get_string_id` (strings hash, ints pass through), so POS keys arrive as
//! u64 hashes while NESTED dict keys (e.g. exception words) stay strings.

use crate::{Error, Result};
use crate::msgpack::MsgValue;
use std::collections::{HashMap, HashSet};

/// The lemmatizer tables en mode="rule" needs
/// (`Lemmatizer.get_lookups_config("rule")`).
#[derive(Debug, Clone, Default)]
pub struct LemmaTables {
    /// lemma_rules: POS hash -> list of (old, new) suffix rules, saved order.
    pub rules: HashMap<u64, Vec<(String, String)>>,
    /// lemma_exc: POS hash -> word -> candidate lemma list.
    pub exc: HashMap<u64, HashMap<String, Vec<String>>>,
    /// lemma_index: POS hash -> set of known base forms.
    pub index: HashMap<u64, HashSet<String>>,
    /// lemma_lookup: surface text -> lemmas (mode="lookup").
    pub lookup: HashMap<String, Vec<String>>,
    /// Table names seen in the file (for validation).
    pub table_names: Vec<String>,
}

impl LemmaTables {
    pub fn from_msgpack(v: &MsgValue) -> Result<LemmaTables> {
        let map = v
            .as_map()
            .ok_or_else(|| Error::BadModel("lookups.bin: top level must be a map".into()))?;
        let mut tables = LemmaTables::default();
        for (name, contents) in map {
            let name = name
                .as_str()
                .ok_or_else(|| Error::BadModel("lookups.bin: table name must be a string".into()))?
                .to_string();
            tables.table_names.push(name.clone());
            match name.as_str() {
                "lemma_rules" => tables.rules = parse_rules(contents)?,
                "lemma_exc" => tables.exc = parse_exc(contents)?,
                "lemma_index" => tables.index = parse_index(contents)?,
                "lemma_lookup" => tables.lookup = parse_lookup(contents)?,
                _ => {} // other tables ignored by this component
            }
        }
        Ok(tables)
    }

    pub fn from_bytes(data: &[u8]) -> Result<LemmaTables> {
        Self::from_msgpack(&crate::msgpack::decode(data)?)
    }
}

fn parse_rules(v: &MsgValue) -> Result<HashMap<u64, Vec<(String, String)>>> {
    let map = v
        .as_map()
        .ok_or_else(|| Error::BadModel("lemma_rules: must be a map".into()))?;
    let mut out = HashMap::new();
    for (k, val) in map {
        let pos = pos_hash(k)?;
        let mut rules = Vec::new();
        for pair in val
            .as_array()
            .ok_or_else(|| Error::BadModel("lemma_rules: rules must be lists".into()))?
        {
            let pair = pair
                .as_array()
                .ok_or_else(|| Error::BadModel("lemma_rules: rule must be [old, new]".into()))?;
            if pair.len() != 2 {
                return Err(Error::BadModel("lemma_rules: rule must have 2 elements".into()));
            }
            let old = pair[0].as_str().ok_or_else(|| {
                Error::BadModel("lemma_rules: rule elements must be strings".into())
            })?;
            let new = pair[1].as_str().ok_or_else(|| {
                Error::BadModel("lemma_rules: rule elements must be strings".into())
            })?;
            rules.push((old.to_string(), new.to_string()));
        }
        out.insert(pos, rules);
    }
    Ok(out)
}

fn parse_exc(v: &MsgValue) -> Result<HashMap<u64, HashMap<String, Vec<String>>>> {
    let map = v
        .as_map()
        .ok_or_else(|| Error::BadModel("lemma_exc: must be a map".into()))?;
    let mut out: HashMap<u64, HashMap<String, Vec<String>>> = HashMap::new();
    for (k, val) in map {
        let pos = pos_hash(k)?;
        let words = val
            .as_map()
            .ok_or_else(|| Error::BadModel("lemma_exc: exceptions must be a map".into()))?;
        let mut entry = HashMap::new();
        for (word, lemmas) in words {
            let word = word
                .as_str()
                .ok_or_else(|| Error::BadModel("lemma_exc: word keys must be strings".into()))?
                .to_string();
            let forms = lemmas
                .as_array()
                .ok_or_else(|| Error::BadModel("lemma_exc: exception values must be lists".into()))?
                .iter()
                .map(|f| {
                    f.as_str()
                        .map(|s| s.to_string())
                        .ok_or_else(|| Error::BadModel("lemma_exc: lemmas must be strings".into()))
                })
                .collect::<Result<Vec<String>>>()?;
            entry.insert(word, forms);
        }
        out.insert(pos, entry);
    }
    Ok(out)
}

fn parse_index(v: &MsgValue) -> Result<HashMap<u64, HashSet<String>>> {
    let map = v
        .as_map()
        .ok_or_else(|| Error::BadModel("lemma_index: must be a map".into()))?;
    let mut out = HashMap::new();
    for (k, val) in map {
        let pos = pos_hash(k)?;
        let words = val
            .as_array()
            .ok_or_else(|| Error::BadModel("lemma_index: values must be lists".into()))?
            .iter()
            .map(|w| {
                w.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| Error::BadModel("lemma_index: words must be strings".into()))
            })
            .collect::<Result<Vec<String>>>()?;
        out.insert(pos, words.into_iter().collect());
    }
    Ok(out)
}

fn parse_lookup(v: &MsgValue) -> Result<HashMap<String, Vec<String>>> {
    let map = v
        .as_map()
        .ok_or_else(|| Error::BadModel("lemma_lookup: must be a map".into()))?;
    let mut out = HashMap::new();
    for (k, val) in map {
        let key = k
            .as_str()
            .ok_or_else(|| Error::BadModel("lemma_lookup: keys must be strings".into()))?
            .to_string();
        let lemmas = match val {
            MsgValue::Str(s) => vec![s.clone()],
            MsgValue::Array(xs) => xs
                .iter()
                .map(|f| {
                    f.as_str()
                        .map(|s| s.to_string())
                        .ok_or_else(|| Error::BadModel("lemma_lookup: list entries must be strings".into()))
                })
                .collect::<Result<Vec<String>>>()?,
            _ => return Err(Error::BadModel("lemma_lookup: values must be strings or lists".into())),
        };
        out.insert(key, lemmas);
    }
    Ok(out)
}

/// Table keys are hashed strings (u64) per `spacy.strings.get_string_id`.
fn pos_hash(k: &MsgValue) -> Result<u64> {
    match k {
        MsgValue::Int(n) => {
            u64::try_from(*n).map_err(|_| Error::BadModel("lookups: negative table key".into()))
        }
        // Some tables may carry string keys if saved from string-keyed dicts
        MsgValue::Str(s) => Ok(spacy_strings::hash_string(s.as_bytes())),
        _ => Err(Error::BadModel("lookups: unsupported table key type".into())),
    }
}

/// Populate `spacy_core::Lookups` from a lookups.bin. Tables are
/// (table name -> {string-hash -> value}) — matching `Table.__setitem__`
/// which hashes keys via `get_string_id`; hash keys are preserved as-is.
pub fn load_vocab_lookups(
    v: &MsgValue,
    vocab_lookups: &mut spacy_core::Lookups,
) -> Result<()> {
    let map = v
        .as_map()
        .ok_or_else(|| Error::BadModel("lookups.bin: top level must be a map".into()))?;
    for (name, contents) in map {
        let name = name
            .as_str()
            .ok_or_else(|| Error::BadModel("lookups.bin: table name must be a string".into()))?
            .to_string();
        let mut table: HashMap<spacy_strings::HashT, String> = HashMap::new();
        if let Some(entries) = contents.as_map() {
            for (k, val) in entries {
                let key = match k {
                    MsgValue::Int(n) => match u64::try_from(*n) {
                        Ok(h) => h,
                        Err(_) => continue,
                    },
                    // string keys hash like Table.__setitem__
                    MsgValue::Str(s) => spacy_strings::hash_string(s.as_bytes()),
                    _ => continue,
                };
                if let Some(val) = val.as_str() {
                    table.insert(key, val.to_string());
                }
            }
        }
        vocab_lookups.tables.insert(name, table);
    }
    Ok(())
}
