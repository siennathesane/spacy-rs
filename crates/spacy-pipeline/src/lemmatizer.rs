//! Port of `spacy/pipeline/lemmatizer.py` — trainable inference path for
//! mode="rule" (en_core_web_sm) and mode="lookup". Candidate generation from
//! lookups tables is pure string logic (`rule_lemmatize_candidates`);
//! `Lemmatizer::process` sets `doc.lemmas[i]` to the FIRST candidate for
//! tokens whose lemma is unset (or always, with overwrite).
//!
//! The `model` field stays a seam: spaCy's Lemmatizer accepts a model for a
//! trainable variant (edit trees live in TrainableLemmatizer); sm ships
//! model=null with mode=rule.

use crate::lookups::LemmaTables;
use crate::{Component, Doc, Error, Pipe, Result};
use spacy_strings::HashT;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Cache key mirrors Python: (orth, pos, morph.key).
type CacheKey = (HashT, HashT, HashT);

pub struct Lemmatizer {
    pub name: String,
    pub mode: LemmaMode,
    pub overwrite: bool,
    pub lookups: LemmaTables,
    pub model: Option<Arc<spacy_nn::Layer>>,
    cache: Mutex<HashMap<CacheKey, Vec<String>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LemmaMode {
    Rule,
    Lookup,
}

impl Lemmatizer {
    pub fn new(name: &str, mode: LemmaMode, overwrite: bool, lookups: LemmaTables) -> Lemmatizer {
        Lemmatizer {
            name: name.to_string(),
            mode,
            overwrite,
            lookups,
            model: None,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// `lookup_lemmatize`: lemma_lookup table entry, defaulting to the token
    /// text. Values may be a string or a list of strings.
    pub fn lookup_lemmatize_candidates(&self, text: &str) -> Vec<String> {
        match self.lookups.lookup.get(text) {
            Some(lemmas) => lemmas.clone(),
            None => vec![text.to_string()],
        }
    }
}

/// `Lemmatizer.rule_lemmatize` without the cache: candidates for one token.
/// `univ_pos` is `token.pos_.lower()`; `morph` is the token's canonical
/// morph string ("" when unset) — it drives `is_base_form`.
pub fn rule_lemmatize_candidates(
    text: &str,
    univ_pos: &str,
    morph: &str,
    tables: &LemmaTables,
) -> Vec<String> {
    // Table keys use spacy.strings.get_string_id: RESERVED SYMBOLS resolve
    // to fixed ids first ("punct" -> 445, "aux" -> 405, "det" -> 415, ...),
    // everything else hashes — plain hash_string("punct") misses the tables.
    let pos_hash = spacy_strings::get_string_id(univ_pos);
    rule_lemmatize_candidates_at(text, univ_pos, pos_hash, morph, tables)
}

/// `spacy.lang.en.lemmatizer.EnglishLemmatizer.is_base_form` — the subclass
/// en_core_web_sm actually loads (the base `Lemmatizer.is_base_form` is a
/// `return False` stub; the en subclass overrides it with this morphology
/// heuristic). `morph_feats` is `token.morph.to_dict()`.
pub fn is_base_form_en(univ_pos: &str, morph_feats: &[(String, String)]) -> bool {
    let get = |field: &str| -> Option<&str> {
        morph_feats
            .iter()
            .find(|(f, _)| f == field)
            .map(|(_, v)| v.as_str())
    };
    if univ_pos == "noun" && get("Number") == Some("Sing") {
        true
    } else if univ_pos == "verb" && get("VerbForm") == Some("Inf") {
        true
    } else if univ_pos == "verb"
        && get("VerbForm") == Some("Fin")
        && get("Tense") == Some("Pres")
        && get("Number").is_none()
    {
        true
    } else if univ_pos == "adj" && get("Degree") == Some("Pos") {
        true
    } else if get("VerbForm") == Some("Inf") {
        true
    } else if get("VerbForm") == Some("None") {
        true
    } else {
        get("Degree") == Some("Pos")
    }
}

/// Core rule lemmatization with the POS id resolved by the caller
/// (`spacy.strings.get_string_id(univ_pos)` — symbol table first, then
/// hash), so differential tests can run without the hashing port. `morph` is the token's canonical morph string.
pub fn rule_lemmatize_candidates_at(
    text: &str,
    univ_pos: &str,
    pos_hash: spacy_strings::HashT,
    morph: &str,
    tables: &LemmaTables,
) -> Vec<String> {
    if univ_pos.is_empty() || univ_pos == "eol" || univ_pos == "space" {
        // ("" triggers W108 in Python)
        return vec![text.to_lowercase()];
    }
    // EnglishLemmatizer.is_base_form: uninflected paradigms lowercase and
    // return early, before the tables check.
    let morph_feats = crate::morph::feats_to_dict(morph).unwrap_or_default();
    if is_base_form_en(univ_pos, &morph_feats) {
        return vec![text.to_lowercase()];
    }
    let index = tables.index.get(&pos_hash);
    let exc = tables.exc.get(&pos_hash);
    let rules = tables.rules.get(&pos_hash);
    // Python checks truthiness: tables present but EMPTY count as missing.
    let empty = |v: Option<&HashMap<String, Vec<String>>>| v.map_or(true, |m| m.is_empty());
    let no_tables = index.map_or(true, |m| m.is_empty())
        && empty(exc)
        && rules.map_or(true, |r| r.is_empty());
    if no_tables {
        // No usable tables for this POS: proper nouns keep their case,
        // everything else is lowercased.
        if univ_pos == "propn" {
            return vec![text.to_string()];
        }
        return vec![text.to_lowercase()];
    }
    let index = index.cloned().unwrap_or_default();
    let exceptions = exc.cloned().unwrap_or_default();
    let rules = rules.cloned().unwrap_or_default();
    let orig = text;
    let string = text.to_lowercase();
    let mut index_forms: Vec<String> = Vec::new();
    let mut non_alpha_forms: Vec<String> = Vec::new();
    let mut oov_forms: Vec<String> = Vec::new();
    for (old, new) in &rules {
        if let Some(prefix) = string.strip_suffix(old.as_str()) {
            let form = format!("{prefix}{new}");
            if form.is_empty() {
                // pass
            } else if index.contains(&form) {
                index_forms.push(form);
            } else if !form.chars().all(|c| c.is_alphabetic()) {
                non_alpha_forms.push(form);
            } else {
                oov_forms.push(form);
            }
        }
    }
    // index forms first, then non-alphabetic; dedup preserving order
    let mut forms: Vec<String> = Vec::new();
    for f in index_forms.into_iter().chain(non_alpha_forms.into_iter()) {
        if !forms.contains(&f) {
            forms.push(f);
        }
    }
    // exceptions prepend: repeated insert(0) means the LAST exception form
    // ends up first (faithful to the Python loop)
    if let Some(exc_forms) = exceptions.get(&string) {
        for f in exc_forms {
            if !forms.contains(f) {
                forms.insert(0, f.clone());
            }
        }
    }
    if forms.is_empty() {
        forms.extend(oov_forms);
    }
    if forms.is_empty() {
        forms.push(orig.to_string());
    }
    forms
}

impl Pipe for Lemmatizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn process(&self, doc: &mut Doc) -> Result<()> {
        // Table validation happened at load time (Errors.E1004/E912 analog).
        for i in 0..doc.len() {
            if !self.overwrite && doc.lemmas[i] != spacy_core::UNSET {
                continue;
            }
            let candidates = match self.mode {
                LemmaMode::Lookup => self.lookup_lemmatize_candidates(doc.word(i)),
                LemmaMode::Rule => {
                    let key: CacheKey = (doc.words[i], doc.pos[i], doc.morphs[i]);
                    let mut cache = self
                        .cache
                        .lock()
                        .map_err(|_| Error::Component("lemmatizer cache poisoned".into()))?;
                    if let Some(hit) = cache.get(&key) {
                        hit.clone()
                    } else {
                        let univ_pos =
                            doc.vocab.strings.get(doc.pos[i]).unwrap_or("").to_lowercase();
                        // canonical morph string ("" when unset), feeding
                        // is_base_form like token.morph.to_dict()
                        let morph = doc.vocab.strings.get(doc.morphs[i]).unwrap_or("");
                        let cands = rule_lemmatize_candidates(
                            doc.word(i),
                            &univ_pos,
                            morph,
                            &self.lookups,
                        );
                        cache.insert(key, cands.clone());
                        cands
                    }
                }
            };
            let lemma = candidates.first().ok_or_else(|| {
                Error::Component(format!(
                    "lemmatizer produced no candidates for '{}'",
                    doc.word(i)
                ))
            })?;
            doc.lemmas[i] = doc.vocab.strings.add(lemma);
        }
        Ok(())
    }
}

impl From<Lemmatizer> for Component {
    fn from(l: Lemmatizer) -> Component {
        Component::Lemmatizer(l)
    }
}
