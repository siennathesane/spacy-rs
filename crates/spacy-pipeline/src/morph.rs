//! Port of `spacy/morphology.pyx` string canonicalization (inference).
//! The Morphology object itself (tag map, analysis table) lives in
//! spacy-core; this module owns the pure string functions this crate needs
//! until they are exposed there.
//!
//! Canonical (normalized) UFEATS: fields `F=V1,V2` separated by `|`, values
//! sorted within a field, fields sorted, empty analysis = "_" (EMPTY_MORPH).
//! Output rendering (`MorphAnalysis.to_json`): the empty morph "_" renders
//! as "".

use crate::{Error, Result};

pub const EMPTY_MORPH: &str = "_";
const FEATURE_SEP: char = '|';
const FIELD_SEP: char = '=';
const VALUE_SEP: char = ',';

/// `Morphology.feats_to_dict`: parse a canonical UFEATS string.
/// Returns an error on malformed features (Python would crash unpacking).
pub fn feats_to_dict(feats: &str) -> Result<Vec<(String, String)>> {
    if feats.is_empty() || feats == EMPTY_MORPH {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for feat in feats.split(FEATURE_SEP) {
        let (field, values) = feat.split_once(FIELD_SEP).ok_or_else(|| {
            Error::Component(format!("malformed morph feature '{feat}' in '{feats}'"))
        })?;
        // values sorted within the field
        let mut vs: Vec<&str> = values.split(VALUE_SEP).collect();
        vs.sort_unstable();
        out.push((field.to_string(), vs.join(&VALUE_SEP.to_string())));
    }
    Ok(out)
}

/// `Morphology.dict_to_feats` / `normalize_features`: canonical string from
/// field/value pairs (values sorted, fields sorted by `Field=Values`).
pub fn dict_to_feats(mut feats: Vec<(String, String)>) -> String {
    if feats.is_empty() {
        return String::new();
    }
    for (_, values) in &mut feats {
        let mut vs: Vec<&str> = values.split(VALUE_SEP).collect();
        vs.sort_unstable();
        *values = vs.join(&VALUE_SEP.to_string());
    }
    let mut parts: Vec<String> = feats
        .into_iter()
        .map(|(f, v)| format!("{f}{FIELD_SEP}{v}"))
        .collect();
    parts.sort_unstable();
    parts.join(&FEATURE_SEP.to_string())
}

/// `Morphology.normalize_features` / the canonical key used by
/// `Morphology.add`: canonical string or "_" when empty.
pub fn canonicalize_morph(features: &str) -> Result<String> {
    let dict = feats_to_dict(features)?;
    let norm = dict_to_feats(dict);
    if norm.is_empty() {
        Ok(EMPTY_MORPH.to_string())
    } else {
        Ok(norm)
    }
}

/// `MorphAnalysis.to_json`: render a canonical morph string for output.
/// The empty morph ("_" / unset) renders as "".
pub fn render_morph(canonical: &str) -> String {
    if canonical == EMPTY_MORPH {
        String::new()
    } else {
        canonical.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_like_python() {
        assert_eq!(canonicalize_morph("").unwrap(), "_");
        assert_eq!(canonicalize_morph("_").unwrap(), "_");
        assert_eq!(canonicalize_morph("PunctType=Peri").unwrap(), "PunctType=Peri");
        assert_eq!(
            canonicalize_morph("VerbForm=Fin|Tense=Pres|Number=Sing|Person=Three").unwrap(),
            "Number=Sing|Person=Three|Tense=Pres|VerbForm=Fin"
        );
        // values sorted within a field
        assert_eq!(canonicalize_morph("Number=Sing,Plur").unwrap(), "Number=Plur,Sing");
    }

    #[test]
    fn renders_empty_as_blank() {
        assert_eq!(render_morph("_"), "");
        assert_eq!(render_morph("Number=Sing"), "Number=Sing");
    }
}
