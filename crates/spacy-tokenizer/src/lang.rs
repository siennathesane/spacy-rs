//! Language-agnostic tokenizer rules: the registry over the per-language data
//! dumped from spaCy v3.8.21 (`spacy/lang/*`).
//!
//! Every rule-tokenizer language (the `spacy.Tokenizer.v1` default factory
//! composing prefix/suffix/infix regexes + exceptions) is covered by embedded
//! JSON data generated from the Python runtime:
//!
//! - prefixes/suffixes/infixes: the exact piece lists the language `Defaults`
//!   carry (post char-class substitution), composed into the final
//!   alternations exactly like `util.compile_{prefix,suffix,infix}_regex`
//!   (empty/whitespace-only pieces skipped, `"^" + piece` / `piece + "$"` /
//!   verbatim infix).
//! - token_match / url_match: the full compiled pattern strings as Python
//!   stores them (the URL pattern arrives with its `(?u)` inline flag; fr/hu/tr
//!   carry their custom TOKEN_MATCH patterns verbatim).
//! - exceptions: the final `nlp.tokenizer.rules` (post update_expansion at
//!   import time), as ORTH/NORM spec pairs keyed by rule text.
//! - stop_words: `Defaults.stop_words`.
//! - like_num: the per-language number/ordinal word lists from
//!   `spacy/lang/<code>/lex_attrs.py` (data only; like_num is a lex attribute
//!   and does not influence tokenization).
//!
//! Chinese (zh) is the one language whose tokenizer is custom code rather than
//! composed regexes (`ChineseTokenizer`, segmenter="char": split the text into
//! individual characters, then `util.get_words_and_spaces`); its tokenizer is
//! ported in [`zh`]. Its data file still feeds `rules("zh")` (stop words etc.),
//! but Doc building must go through [`zh::tokenize`].
//!
//! Excluded languages (spaCy raises without optional external tokenizer
//! dependencies, per project decision): ja (sudachipy), ko (mecab-ko),
//! th (pythainlp), vi (pyvi).

pub mod zh;

#[path = "lang_gen.rs"]
mod lang_gen;

use super::{Error, Exception, LangRules, Result};
use std::collections::HashSet;

/// All supported language codes (sorted ascending). The pipeline/CLI can
/// iterate this to build `spacy.blank(code)` equivalents.
pub fn supported_codes() -> &'static [&'static str] {
    lang_gen::SUPPORTED_CODES
}

/// Rules for a language code (case-insensitive), parsed from the embedded
/// data. Unknown codes yield [`Error::UnknownLanguage`] (the message lists
/// every supported code).
pub fn try_rules(code: &str) -> Result<LangRules> {
    let lower = code.to_lowercase();
    let data = lang_gen::LANG_DATA
        .binary_search_by(|(c, _)| (*c).cmp(lower.as_str()))
        .ok()
        .map(|i| lang_gen::LANG_DATA[i].1)
        .ok_or_else(|| Error::UnknownLanguage(code.to_string()))?;
    parse_lang_rules(data)
}

/// Rules for a language code; panics only on unknown codes or malformed
/// embedded data (static-data bugs, not input conditions).
pub fn rules(code: &str) -> LangRules {
    try_rules(code).unwrap_or_else(|e| panic!("embedded tokenizer rules for {code:?}: {e}"))
}

/// Parse one language's consolidated data file (generated layout, same
/// ORTH/NORM exception shape as `en_exceptions.json`). Unlike `en::try_rules`
/// (which stores the raw `URL_PATTERN` and prepends `(?u)`), the dumped
/// `token_match`/`url_match` strings are the exact compiled patterns Python
/// holds and are used verbatim.
fn parse_lang_rules(data: &str) -> Result<LangRules> {
    let json: serde_json::Value =
        serde_json::from_str(data).map_err(|e| Error::Json(e.to_string()))?;

    let strings = |key: &str| -> Result<Vec<String>> {
        let v = json
            .get(key)
            .ok_or_else(|| Error::Json(format!("{key}: missing key")))?;
        let arr = v
            .as_array()
            .ok_or_else(|| Error::Json(format!("{key}: expected array")))?;
        arr.iter()
            .map(|x| x.as_str().map(|s| s.to_string()))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Json(format!("{key}: expected array of strings")))
    };

    let prefixes = strings("prefixes")?;
    let suffixes = strings("suffixes")?;
    let infixes = strings("infixes")?;
    let token_match = json
        .get("token_match")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let url_match = json
        .get("url_match")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let mut exceptions = Vec::new();
    let obj = json
        .get("exceptions")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::Json("exceptions: expected object".into()))?;
    for (text, specs) in obj {
        let specs = specs
            .as_array()
            .ok_or_else(|| Error::Json(format!("exceptions[{text:?}]: expected array")))?;
        let mut orths = Vec::with_capacity(specs.len());
        let mut norms = Vec::with_capacity(specs.len());
        for spec in specs {
            let pair = spec.as_array().ok_or_else(|| {
                Error::Json(format!("exceptions[{text:?}]: expected [orth, norm] pairs"))
            })?;
            if pair.len() != 2 {
                return Err(Error::Json(format!(
                    "exceptions[{text:?}]: expected [orth, norm] pairs"
                )));
            }
            let orth = pair[0].as_str().ok_or_else(|| {
                Error::Json(format!("exceptions[{text:?}]: orth must be a string"))
            })?;
            let norm = pair[1].as_str().map(|s| s.to_string());
            orths.push(orth.to_string());
            norms.push(norm);
        }
        let exc = Exception {
            text: text.clone(),
            orths,
            norms,
            flags: Vec::new(),
        };
        exc.validate()?;
        exceptions.push(exc);
    }

    let stop_words: HashSet<String> = json
        .get("stop_words")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::Json("stop_words: expected array".into()))?
        .iter()
        .map(|v| v.as_str().map(|s| s.to_string()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::Json("stop_words: expected strings".into()))?
        .into_iter()
        .collect();

    Ok(LangRules {
        prefixes,
        suffixes,
        infixes,
        exceptions,
        token_match,
        url_match,
        stop_words,
        filters: Vec::new(),
        faster_heuristics: true,
    })
}
