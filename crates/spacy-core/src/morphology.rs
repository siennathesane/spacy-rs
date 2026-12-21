//! Port of `spacy/morphology.pyx` (inference parts): canonical UFEATS
//! normalization + the tag map format consumed by the attribute ruler
//! (`spacy/pipeline/attributeruler.py::load_from_tag_map`).

use spacy_strings::{HashT, StringStore};

use crate::{pos_id, Error, Result};

/// Port of `spacy.morphology.Morphology`. Analyses are keyed by the hash of
/// their canonical UFEATS string; the canonical string is stored so
/// `get`/`morph_` can render it (the Cython version stores the string in the
/// vocab and reads it back via `strings[tag.key]`).
#[derive(Debug, Default, Clone)]
pub struct Morphology {
    /// hash of canonical UFEATS string → canonical string.
    pub tags: elsa::sync::FrozenMap<HashT, Box<str>>,
}

impl Morphology {
    /// `Morphology.FEATURE_SEP`.
    pub const FEATURE_SEP: char = '|';
    /// `Morphology.FIELD_SEP`.
    pub const FIELD_SEP: char = '=';
    /// `Morphology.VALUE_SEP`.
    pub const VALUE_SEP: char = ',';
    /// `Morphology.EMPTY_MORPH = symbols.NAMES[symbols._]` — `"_"` (not an
    /// empty string, so unset morph (hash 0) can be distinguished from an
    /// explicitly empty analysis (hash 456)). Both render as `""` through
    /// `Token.morph_` (see morphanalysis.pyx `to_json`).
    pub const EMPTY_MORPH: &'static str = "_";

    /// Port of `Morphology.add` for string input (UFEATS format, as used by
    /// `Doc.__init__` morphs and `load_from_tag_map`). An empty string is
    /// normalized to `EMPTY_MORPH`. Returns the analysis hash.
    pub fn add(&self, strings: &StringStore, features: &str) -> HashT {
        let norm = Self::normalize_features(features);
        let key = strings.add(&norm);
        self.tags.insert(key, norm.into_boxed_str());
        key
    }

    /// Port of `Morphology.add` for dict input (`{"Number": "Sing"}` or
    /// multi-value `{"Number": "Sing,Plur"}`), as the tagger's `set_morph`
    /// and `intify_attrs`-produced dicts use. Values may contain
    /// comma-separated parts which are sorted.
    pub fn add_dict(&self, strings: &StringStore, features: &[(&str, &str)]) -> HashT {
        let feats = Self::dict_to_feats(&features.iter().map(|(f, v)| (*f, *v)).collect::<Vec<_>>());
        self.add(strings, &feats)
    }

    /// Port of `Morphology.get`: the canonical string of an analysis hash;
    /// `""` when the hash is unset/unknown.
    pub fn get(&self, morph: HashT, strings: &StringStore) -> String {
        match self.tags.get(&morph) {
            Some(s) => strings.get(morph).unwrap_or(s).to_string(),
            None => String::new(),
        }
    }

    /// Port of `Morphology.normalize_features`: parse (or accept) features,
    /// sort fields and values, join as `Field=V1,V2|Field2=V3`; empty input
    /// becomes `EMPTY_MORPH` ("_").
    pub fn normalize_features(features: &str) -> String {
        let dict = Self::feats_to_dict(features);
        // normalize_attrs: POS values canonicalized to the UD name; values
        // already value-sorted by feats_to_dict (idempotent).
        let entries: Vec<(String, String)> =
            dict.into_iter().map(|(f, v)| normalize_attrs_entry(&f, &v)).collect();
        // normalized UFEATS string with sorted fields and values
        let joined = join_features(&entries);
        if joined.is_empty() {
            Self::EMPTY_MORPH.to_string()
        } else {
            joined
        }
    }

    /// Port of `Morphology.feats_to_dict`: parse `"Field=V|Field2=V2"` into
    /// (field, comma-joined sorted values) pairs. `""`/`"_"` → empty.
    /// Duplicate fields collapse Python-dict style: the LAST value wins
    /// (`"Aspect=Perf|Aspect=Prosp"` → `Aspect=Prosp`).
    pub fn feats_to_dict(feats: &str) -> Vec<(String, String)> {
        if feats.is_empty() || feats == Self::EMPTY_MORPH {
            return Vec::new();
        }
        let mut dict: Vec<(String, String)> = Vec::new();
        for feat in feats.split(Self::FEATURE_SEP) {
            if let Some((field, values)) = feat.split_once(Self::FIELD_SEP) {
                let values = normalize_values(values);
                if let Some(entry) = dict.iter_mut().find(|(f, _)| f == field) {
                    entry.1 = values;
                } else {
                    dict.push((field.to_string(), values));
                }
            }
        }
        dict
    }

    /// Port of `Morphology.dict_to_feats`.
    pub fn dict_to_feats(feats_dict: &[(&str, &str)]) -> String {
        if feats_dict.is_empty() {
            return String::new();
        }
        let entries: Vec<(String, String)> = feats_dict
            .iter()
            .map(|(f, v)| (f.to_string(), normalize_values(v)))
            .collect();
        join_features(&entries)
    }
}

/// Port of the value-sorting in `normalize_attrs`: comma-separated values
/// are sorted (`"Plur,Sing"` → `"Sing,Plur"`).
fn normalize_values(values: &str) -> String {
    let mut parts: Vec<&str> = values.split(Morphology::VALUE_SEP).collect();
    parts.sort_unstable();
    parts.join(&Morphology::VALUE_SEP.to_string())
}

/// Port of the per-entry behavior of `normalize_attrs` (string keys/values):
/// a `POS` field (any case) with a valid UD name value (any case) is
/// canonicalized to `POS=<UPPERCASE UD NAME>`; other fields pass through.
fn normalize_attrs_entry(field: &str, value: &str) -> (String, String) {
    if field == "POS" || field.to_uppercase() == "POS" {
        if pos_id(&value.to_uppercase()).is_some() {
            return ("POS".to_string(), value.to_uppercase());
        }
        return ("POS".to_string(), value.to_string());
    }
    (field.to_string(), value.to_string())
}

/// Join (field, values) pairs as sorted `Field=Values` with `|` (port of the
/// `FEATURE_SEP.join(sorted([...]))` in normalize_features/dict_to_feats).
fn join_features(entries: &[(String, String)]) -> String {
    let mut parts: Vec<String> = entries
        .iter()
        .map(|(f, v)| format!("{f}={v}"))
        .collect();
    parts.sort();
    parts.join(&Morphology::FEATURE_SEP.to_string())
}

/// Port of `TagMapType` handling in
/// `spacy/pipeline/attributeruler.py::load_from_tag_map`:
/// `tag_map.json` maps a fine-grained tag to `{"POS": ..., "Morph": ...}`
/// (older files may use `"MORPH"`). Each entry becomes tag hash →
/// (POS enum value, morph analysis hash), exactly what the attribute ruler
/// assigns to tokens with `{"TAG": tag}`.
#[derive(Debug, Default, Clone)]
pub struct TagMap {
    pub entries: std::collections::HashMap<HashT, (HashT, HashT)>,
}

impl TagMap {
    /// Parse tag_map.json. Keys: tag strings; values: `{"POS": str,
    /// "Morph"/"MORPH": str}`. POS is converted via `parts_of_speech.IDS`
    /// (intified), morph via `Morphology.add` (canonicalized). A missing or
    /// empty morph becomes the `EMPTY_MORPH` analysis (hash 456), matching
    /// `load_from_tag_map`'s `morph_attrs` handling (it adds `""` → "_").
    pub fn from_json(bytes: &[u8], strings: &StringStore, morph: &Morphology) -> Result<TagMap> {
        let raw: std::collections::HashMap<String, std::collections::HashMap<String, serde_json::Value>> =
            serde_json::from_slice(bytes)?;
        let mut entries = std::collections::HashMap::new();
        for (tag, attrs) in raw {
            let pos_name = attrs
                .get("POS")
                .and_then(|v| v.as_str())
                .ok_or_else(|| Error::Other(format!("tag_map entry for {tag:?} missing POS")))?;
            let pos = pos_id(&pos_name.to_uppercase())
                .ok_or_else(|| Error::Other(format!("unknown POS {pos_name:?} in tag_map")))?;
            let morph_str = attrs
                .get("Morph")
                .or_else(|| attrs.get("MORPH"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let morph_key = morph.add(strings, morph_str);
            entries.insert(strings.add(&tag), (pos, morph_key));
        }
        Ok(TagMap { entries })
    }

    /// Port of `load_from_tag_map`'s morph normalization: given a tag and
    /// attrs, return the canonical morph string that would be assigned
    /// ("" morphs become the EMPTY_MORPH string, rendered as "" by morph_).
    pub fn morph_string_for(&self, tag: HashT, strings: &StringStore, morph: &Morphology) -> String {
        match self.entries.get(&tag) {
            Some((_, morph_key)) => render_morph(*morph_key, strings, morph),
            None => String::new(),
        }
    }
}

/// Render a morph analysis hash the way `Token.morph_` does
/// (`MorphAnalysis.to_json`): unset (0) and `EMPTY_MORPH` render as `""`.
pub fn render_morph(morph: HashT, strings: &StringStore, morphology: &Morphology) -> String {
    if morph == 0 {
        return String::new();
    }
    let s = match strings.get(morph) {
        Some(s) => s.to_string(),
        None => morphology.get(morph, strings),
    };
    if s == Morphology::EMPTY_MORPH {
        String::new()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_sorts_fields_and_values() {
        assert_eq!(
            Morphology::normalize_features("Person=3|Number=Sing"),
            "Number=Sing|Person=3"
        );
        assert_eq!(
            Morphology::normalize_features("Mood=Ind|Number=Sing,Plur|Person=3"),
            "Mood=Ind|Number=Plur,Sing|Person=3"
        );
        assert_eq!(Morphology::normalize_features(""), "_");
        assert_eq!(Morphology::normalize_features("_"), "_");
        // idempotent on canonical input
        let can = "Number=Sing|Person=3";
        assert_eq!(Morphology::normalize_features(can), can);
    }

    #[test]
    fn add_get_roundtrip() {
        let strings = StringStore::new();
        let m = Morphology::default();
        let k1 = m.add(&strings, "Number=Sing|Person=3");
        let k2 = m.add(&strings, "Person=3|Number=Sing");
        assert_eq!(k1, k2);
        assert_eq!(m.get(k1, &strings), "Number=Sing|Person=3");
        let ke = m.add(&strings, "");
        assert_eq!(ke, strings.add("_"));
        assert_eq!(m.get(ke, &strings), "_");
        // unset
        assert_eq!(m.get(0, &strings), "");
    }

    #[test]
    fn tagmap_json() {
        let strings = StringStore::new();
        let m = Morphology::default();
        let tm = TagMap::from_json(
            br#"{"NN": {"POS": "NOUN", "Morph": "Number=sing"}, "VBZ": {"POS": "AUX", "Morph": ""}}"#,
            &strings,
            &m,
        )
        .unwrap();
        let nn = strings.add("NN");
        let (pos, morph) = tm.entries[&nn];
        assert_eq!(pos, 92);
        assert_eq!(morph, strings.add("Number=sing"));
        let vbz = strings.add("VBZ");
        let (pos, morph) = tm.entries[&vbz];
        assert_eq!(pos, 87); // AUX
        assert_eq!(morph, strings.add("_")); // empty morph → EMPTY_MORPH hash
        assert_eq!(render_morph(morph, &strings, &m), "");
    }
}
