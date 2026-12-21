//! Parser for the `tokenizer` file in a model package: a single msgpack map
//! with the keys `prefix_search`, `suffix_search`, `infix_finditer`,
//! `token_match`, `url_match` (regex pattern strings or None),
//! `exceptions` (dict chunk -> list of {attr_id: value} dicts, attr ids are
//! ORTH=65, NORM=67; keys sorted on save) and `faster_heuristics` (bool).
//! Port of `spacy/tokenizer.pyx` `to_bytes`/`from_bytes` file format.
//!
//! Loading order (seam with spacy-tokenizer): the tokenizer is FIRST built
//! from the language defaults (`spacy_tokenizer::en::rules()`, mirroring
//! `create_tokenizer` using `nlp.Defaults`), THEN the state in this file is
//! applied on top (regexes replaced, rules loaded last with sorted keys).

use crate::{Error, Result};
use crate::msgpack::MsgValue;

/// spacy/attrs.pyx IDS values used in tokenizer exception entries.
pub const ATTR_ORTH: u64 = 65;
pub const ATTR_NORM: u64 = 67;

/// One special-case exception entry: list of (attr id, string value) pairs,
/// e.g. [(65, "can"), (65, "not")] for "can't" -> [can, not].
#[derive(Debug, Clone, PartialEq)]
pub struct ExceptionEntry {
    pub orths: Vec<(u64, String)>,
}

/// Parsed contents of the `tokenizer` file.
#[derive(Debug, Clone, Default)]
pub struct TokenizerFileState {
    pub prefix_search: Option<String>,
    pub suffix_search: Option<String>,
    pub infix_finditer: Option<String>,
    pub token_match: Option<String>,
    pub url_match: Option<String>,
    /// (chunk, entries) in the saved key order (sorted by chunk string).
    pub exceptions: Vec<(String, Vec<ExceptionEntry>)>,
    pub faster_heuristics: bool,
}

impl TokenizerFileState {
    pub fn from_msgpack(v: &MsgValue) -> Result<TokenizerFileState> {
        let pattern = |key: &str| -> Result<Option<String>> {
            match v.get(key) {
                None | Some(MsgValue::Nil) => Ok(None),
                Some(MsgValue::Str(s)) => Ok(Some(s.clone())),
                Some(other) => Err(Error::BadModel(format!(
                    "tokenizer file: unexpected value for '{key}': {other:?}"
                ))),
            }
        };
        let mut state = TokenizerFileState {
            prefix_search: pattern("prefix_search")?,
            suffix_search: pattern("suffix_search")?,
            infix_finditer: pattern("infix_finditer")?,
            token_match: pattern("token_match")?,
            url_match: pattern("url_match")?,
            exceptions: Vec::new(),
            faster_heuristics: v.get("faster_heuristics").and_then(|b| b.as_bool()).unwrap_or(true),
        };
        if let Some(MsgValue::Map(entries)) = v.get("exceptions") {
            for (k, val) in entries {
                let chunk = k
                    .as_str()
                    .ok_or_else(|| Error::BadModel("tokenizer file: non-string exception chunk".into()))?
                    .to_string();
                let mut orths = Vec::new();
                for entry in val
                    .as_array()
                    .ok_or_else(|| Error::BadModel("tokenizer file: exception entries must be a list".into()))?
                {
                    let dict = entry
                        .as_map()
                        .ok_or_else(|| Error::BadModel("tokenizer file: exception entry must be a dict".into()))?;
                    let mut attrs = Vec::new();
                    for (ak, av) in dict {
                        let id = ak
                            .as_i64()
                            .ok_or_else(|| {
                                Error::BadModel("tokenizer file: exception attr id must be an int".into())
                            })?;
                        let val = av
                            .as_str()
                            .ok_or_else(|| {
                                Error::BadModel("tokenizer file: exception attr value must be a string".into())
                            })?;
                        attrs.push((id as u64, val.to_string()));
                    }
                    orths.push(ExceptionEntry { orths: attrs });
                }
                state.exceptions.push((chunk, orths));
            }
        }
        Ok(state)
    }

    pub fn from_bytes(data: &[u8]) -> Result<TokenizerFileState> {
        Self::from_msgpack(&crate::msgpack::decode(data)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_package_state() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/tokenizer_state.msgpack_container"
        );
        let data = std::fs::read(path).unwrap();
        let state = TokenizerFileState::from_bytes(&data).unwrap();
        assert!(state.prefix_search.is_some());
        assert!(state.token_match.is_none());
        assert!(state.faster_heuristics);
        // 1347 special-case chunks in en_core_web_sm 3.8.0
        assert_eq!(state.exceptions.len(), 1347);
        // whitespace exceptions map to themselves
        let ws = state.exceptions.iter().find(|(c, _)| c == " ").unwrap();
        assert_eq!(ws.1.len(), 1);
        assert_eq!(ws.1[0].orths, vec![(ATTR_ORTH, " ".to_string())]);
    }
}
