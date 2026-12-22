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
    /// Language-specific rule algorithm (spacy/lang/<lang>/lemmatizer.py
    /// subclasses override rule_lemmatize; languages without a subclass use
    /// the base algorithm, which is the English one). Only affects
    /// mode="rule"; lookup mode is shared.
    pub flavor: RuleFlavor,
    pub overwrite: bool,
    pub lookups: LemmaTables,
    pub model: Option<Arc<spacy_nn::Layer>>,
    /// mode="pymorphy3" analyzer (spacy-pymorphy); None for other modes.
    pub pymorphy: Option<Arc<spacy_pymorphy::PymorphyAnalyzer>>,
    cache: Mutex<HashMap<CacheKey, Vec<String>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LemmaMode {
    Rule,
    Lookup,
    /// mode="pymorphy3" (ru/uk models): the analyzer lives on the pipe
    /// (`pymorphy` field); candidates come from spacy-pymorphy.
    Pymorphy3,
}

/// `rule_lemmatize` flavor per package language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuleFlavor {
    /// Base `Lemmatizer.rule_lemmatize` (spacy/pipeline/lemmatizer.py) with
    /// `EnglishLemmatizer.is_base_form`.
    #[default]
    English,
    /// `FrenchLemmatizer` / `CatalanLemmatizer` (identical algorithm):
    /// restricted POS set, index/exceptions/rules with lookup-table
    /// fallback.
    FrenchCatalan,
    /// `SpanishLemmatizer`: morph-feature rule-group selection
    /// (lemma_rules_groups) with per-POS lemmatize_* helpers.
    Spanish,
    /// `MacedonianLemmatizer`: јќи strip + simplified rule/index/exc loop.
    Macedonian,
}

impl RuleFlavor {
    /// The lemmatizer subclass a language package resolves to
    /// (spacy/lang/<lang>/__init__.py make_lemmatizer).
    pub fn for_lang(lang: &str) -> RuleFlavor {
        match lang {
            "fr" | "ca" => RuleFlavor::FrenchCatalan,
            "es" => RuleFlavor::Spanish,
            "mk" => RuleFlavor::Macedonian,
            _ => RuleFlavor::English,
        }
    }
}

impl Lemmatizer {
    pub fn new(name: &str, mode: LemmaMode, overwrite: bool, lookups: LemmaTables) -> Lemmatizer {
        Lemmatizer::with_flavor(name, mode, overwrite, lookups, RuleFlavor::default())
    }

    pub fn with_flavor(
        name: &str,
        mode: LemmaMode,
        overwrite: bool,
        lookups: LemmaTables,
        flavor: RuleFlavor,
    ) -> Lemmatizer {
        Lemmatizer {
            name: name.to_string(),
            mode,
            flavor,
            overwrite,
            lookups,
            model: None,
            pymorphy: None,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// `lookup_lemmatize`: lemma_lookup table entry, defaulting to the token
    /// text. `Table.get` hashes the string key (`get_string_id` — reserved
    /// symbols first, then the hash), matching the hash-keyed table.
    pub fn lookup_lemmatize_candidates(&self, text: &str) -> Vec<String> {
        match self.lookups.lookup.get(&spacy_strings::get_string_id(text)) {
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
                LemmaMode::Pymorphy3 => {
                    // Python's Lemmatizer caches the same (orth, pos, morph)
                    // key for pymorphy3 mode.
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
                        // canonical morph string ("" when unset) — pymorphy3
                        // candidates filter by UD morph features like Python.
                        let morph = doc.vocab.strings.get(doc.morphs[i]).unwrap_or("");
                        let cands = self
                            .pymorphy
                            .as_ref()
                            .ok_or_else(|| {
                                Error::Component("pymorphy3 analyzer missing".into())
                            })?
                            .pymorphy3_lemmatize_candidates(doc.word(i), &univ_pos, &morph);
                        cache.insert(key, cands.clone());
                        cands
                    }
                }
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
                        // is_base_form / the feature sets like token.morph
                        let morph = doc.vocab.strings.get(doc.morphs[i]).unwrap_or("");
                        let cands = match self.flavor {
                            RuleFlavor::English => rule_lemmatize_candidates(
                                doc.word(i),
                                &univ_pos,
                                morph,
                                &self.lookups,
                            ),
                            RuleFlavor::FrenchCatalan => rule_lemmatize_candidates_fr_ca(
                                doc.word(i),
                                &univ_pos,
                                &self.lookups,
                            ),
                            RuleFlavor::Spanish => rule_lemmatize_candidates_es(
                                doc.word(i),
                                &univ_pos,
                                morph,
                                doc.is_sent_start(i).unwrap_or(false),
                                &self.lookups,
                            ),
                            RuleFlavor::Macedonian => {
                                rule_lemmatize_candidates_mk(
                                    doc.word(i),
                                    &univ_pos,
                                    &self.lookups,
                                )
                            }
                        };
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

/// `FrenchLemmatizer.rule_lemmatize` == `CatalanLemmatizer.rule_lemmatize`
/// (spacy/lang/{fr,ca}/lemmatizer.py — identical copies). Restricted POS
/// set; index/exceptions-first, rules only when nothing found yet, lookup
/// table as the final fallback (token itself if absent). All lookup keys are
/// the lowercased token text.
fn rule_lemmatize_candidates_fr_ca(
    text: &str,
    univ_pos: &str,
    tables: &LemmaTables,
) -> Vec<String> {
    if univ_pos.is_empty() || univ_pos == "eol" || univ_pos == "space" {
        return vec![text.to_lowercase()];
    }
    // `"lemma_rules" not in self.lookups or univ_pos not in (...)` —
    // restricted POS set; everything else goes straight to lookup_lemmatize.
    const POS_SET: [&str; 11] = [
        "noun", "verb", "adj", "adp", "adv", "aux", "cconj", "det", "pron", "punct", "sconj",
    ];
    if !tables.has_table("lemma_rules") || !POS_SET.contains(&univ_pos) {
        // base `lookup_lemmatize`: table.get(token.text, token.text)
        return lookup_candidates(text, tables);
    }
    let string = text.to_lowercase();
    let index = tables.index_for(univ_pos);
    let exceptions = tables.exc_for(univ_pos, &string).unwrap_or_default();
    let rules = tables.rules_for(univ_pos);
    let mut forms: Vec<String> = Vec::new();
    // first try lookup in table based on upos
    if index.contains(&string) {
        return vec![string];
    }
    // then add anything in the exceptions table
    forms.extend(exceptions);
    // if nothing found yet, use the rules
    let mut oov_forms: Vec<String> = Vec::new();
    if forms.is_empty() {
        for (old, new) in &rules {
            if let Some(prefix) = string.strip_suffix(old.as_str()) {
                let form = format!("{prefix}{new}");
                if form.is_empty() {
                    // pass
                } else if index.contains(&form) || !is_alpha(&form) {
                    forms.push(form);
                } else {
                    oov_forms.push(form);
                }
            }
        }
    }
    // if still nothing, add the oov forms from rules
    if forms.is_empty() {
        forms.extend(oov_forms);
    }
    // use lookups, which fall back to the token itself
    if forms.is_empty() {
        let key = spacy_strings::get_string_id(&string);
        let lemma = tables
            .lookup
            .get(&key)
            .and_then(|v| v.first().cloned())
            .unwrap_or_else(|| string.clone());
        forms.push(lemma);
    }
    dedup_preserve_order(&mut forms);
    forms
}

/// `MacedonianLemmatizer.rule_lemmatize` (spacy/lang/mk/lemmatizer.py).
/// јќи-ending words strip the suffix and switch to the verb tables; rule
/// forms only enter via index/non-alpha (no oov fallback), exceptions
/// prepend, original token is the last resort.
fn rule_lemmatize_candidates_mk(text: &str, univ_pos: &str, tables: &LemmaTables) -> Vec<String> {
    let mut univ_pos = univ_pos.to_string();
    let mut string = text.to_string();
    if univ_pos.is_empty() || univ_pos == "eol" || univ_pos == "space" {
        return vec![text.to_lowercase()];
    }
    if string.ends_with("јќи") {
        string = string.chars().take(string.chars().count() - 3).collect();
        univ_pos = "verb".to_string();
    }
    let pos_hash = spacy_strings::get_string_id(&univ_pos);
    let index_raw = tables.index.get(&pos_hash);
    let exc_raw = tables.exc.get(&pos_hash);
    let rules_raw = tables.rules.get(&pos_hash);
    // truthiness over the three tables for THIS pos: all missing/empty ->
    // keep the (possibly suffix-stripped) string, lowercased unless propn
    let empty = index_raw.map_or(true, |s| s.is_empty())
        && exc_raw.map_or(true, |m| m.is_empty())
        && rules_raw.map_or(true, |r| r.is_empty());
    if empty {
        if univ_pos == "propn" {
            return vec![string];
        }
        return vec![string.to_lowercase()];
    }
    let index = tables.index_for(&univ_pos);
    let exceptions = tables.exc_for(&univ_pos, &string).unwrap_or_default();
    let rules = tables.rules_for(&univ_pos);
    let orig = string.clone();
    let string = string.to_lowercase();
    let mut forms: Vec<String> = Vec::new();
    for (old, new) in &rules {
        if let Some(prefix) = string.strip_suffix(old.as_str()) {
            let form = format!("{prefix}{new}");
            if form.is_empty() {
                continue;
            }
            if index.contains(&form) || !is_alpha(&form) {
                forms.push(form);
            }
        }
    }
    dedup_preserve_order(&mut forms);
    for form in exceptions {
        if !forms.contains(&form) {
            forms.insert(0, form);
        }
    }
    if forms.is_empty() {
        forms.push(orig);
    }
    forms
}

/// `SpanishLemmatizer.rule_lemmatize` (spacy/lang/es/lemmatizer.py).
/// `morph` is the token's canonical morph string ("" unset) — its
/// Feat=Value pairs form the feature set; `sent_start` feeds the
/// closed-class lowercase rule.
fn rule_lemmatize_candidates_es(
    text: &str,
    univ_pos: &str,
    morph: &str,
    sent_start: bool,
    tables: &LemmaTables,
) -> Vec<String> {
    let pos = univ_pos;
    if pos.is_empty() || pos == "eol" || pos == "space" {
        return vec![text.to_lowercase()];
    }
    if matches!(
        pos,
        "adp" | "cconj" | "intj" | "part" | "propn" | "punct" | "sconj" | "sym" | "x"
    ) {
        if sent_start && pos != "propn" {
            return vec![text.to_lowercase()];
        }
        return vec![text.to_string()];
    }
    // features = set(token.morph): the "Feat=Value" strings
    let features: std::collections::HashSet<String> = crate::morph::feats_to_dict(morph)
        .unwrap_or_default()
        .into_iter()
        .map(|(f, v)| format!("{f}={v}"))
        .collect();
    let string = text.to_lowercase();
    // exceptions table first
    if let Some(lemmas) = tables.exc_for(pos, &string) {
        return lemmas;
    }
    let rule_pos = if pos == "aux" { "verb" } else { pos };
    let rule = select_rule_es(rule_pos, &features, tables);
    let index = tables.index_for(rule_pos);
    let lemmas = match rule_pos {
        "adj" => es_suffix_rules_group(&string, &features, rule.as_deref(), &index, tables),
        "noun" => es_suffix_rules_group(&string, &features, rule.as_deref(), &index, tables),
        "adv" => es_lemmatize_adv(&string, tables),
        "det" => es_lemmatize_det_pron(&string, &index, tables, true),
        "pron" => es_lemmatize_det_pron(&string, &index, tables, false),
        "num" => es_lemmatize_num(&string, tables),
        "verb" => es_lemmatize_verb(&string, &features, rule.as_deref(), &index, tables),
        // no lemmatize_<pos> method for other POS (Python would raise
        // AttributeError -> error handler leaves the lemma unset; we mirror
        // the observable result with the lowercased token)
        _ => vec![string],
    };
    let mut lemmas = lemmas;
    dedup_preserve_order(&mut lemmas);
    lemmas
}

/// `SpanishLemmatizer.select_rule`: first rule-group whose features are a
/// subset of the token's features (lemma_rules_groups keyed by rule_pos).
fn select_rule_es(
    rule_pos: &str,
    features: &std::collections::HashSet<String>,
    tables: &LemmaTables,
) -> Option<String> {
    let groups = tables
        .rules_groups
        .get(&spacy_strings::get_string_id(rule_pos))?;
    for (name, feats) in groups {
        if feats.iter().all(|f| features.contains(f)) {
            return Some(name.clone());
        }
    }
    None
}

/// The shared `lemmatize_adj` / `lemmatize_noun` body: suffix rules from the
/// selected named group, accent alternations for plurals, index filtering.
fn es_suffix_rules_group(
    word: &str,
    features: &std::collections::HashSet<String>,
    rule: Option<&str>,
    index: &std::collections::HashSet<String>,
    tables: &LemmaTables,
) -> Vec<String> {
    let mut possible_lemmas = Vec::new();
    let rule_name = rule.unwrap_or("");
    for (old, new) in tables.rules_for(rule_name) {
        if let Some(prefix) = word.strip_suffix(old.as_str()) {
            let possible_lemma = format!("{prefix}{new}");
            if possible_lemma != word {
                possible_lemmas.push(possible_lemma);
            }
        }
    }
    // Additional rule for plurals that go from esdrújula to grave and end
    // in 'n' or 's', e.g. jóvenes -> joven, órdenes -> orden
    if features.contains("Number=Plur") {
        let mut additional = Vec::new();
        for possible_lemma in &possible_lemmas {
            if possible_lemma.ends_with('n') || possible_lemma.ends_with('s') {
                for (old, new) in tables.rules_for("accents") {
                    // re.sub(old, new, lemma): all occurrences
                    additional.push(possible_lemma.replace(old.as_str(), &new));
                }
            }
        }
        possible_lemmas.extend(additional);
    }
    let selected: Vec<String> = possible_lemmas
        .iter()
        .filter(|l| index.contains(*l))
        .cloned()
        .collect();
    if !selected.is_empty() {
        selected
    } else if !possible_lemmas.is_empty() {
        possible_lemmas
    } else {
        vec![word.to_string()]
    }
}

/// `lemmatize_adv`: exact-match adverb table, else the word itself.
fn es_lemmatize_adv(word: &str, tables: &LemmaTables) -> Vec<String> {
    for (old, new) in tables.rules_for("adverbs") {
        if word == old {
            return vec![new];
        }
    }
    vec![word.to_string()]
}

/// `lemmatize_det` / `lemmatize_pron`: exact tables, then general
/// suffix rules (det/pron only differ in the general table and whether
/// unchanged candidates are kept), then index filtering with the original
/// word appended.
fn es_lemmatize_det_pron(
    word: &str,
    index: &std::collections::HashSet<String>,
    tables: &LemmaTables,
    is_det: bool,
) -> Vec<String> {
    let specific = if is_det { "det" } else { "pron" };
    for (old, new) in tables.rules_for(specific) {
        if word == old {
            return vec![new];
        }
    }
    for (old, new) in tables.rules_for("det_and_pron_fixed") {
        if word == old {
            return vec![new];
        }
    }
    let mut possible_lemmas = Vec::new();
    for (old, new) in tables.rules_for("det_and_pron_general") {
        let possible_lemma = match word.strip_suffix(old.as_str()) {
            Some(prefix) => format!("{prefix}{new}"),
            // re.sub(old + "$", new, word) with a non-matching pattern
            // returns the word unchanged — and lemmatize_det appends EVERY
            // rule result (no != word check, unlike lemmatize_pron), so a
            // non-matching rule still contributes the word itself
            None => word.to_string(),
        };
        // det keeps unchanged candidates (append unconditionally); pron
        // only records actual changes
        if is_det || possible_lemma != word {
            possible_lemmas.push(possible_lemma);
        }
    }
    possible_lemmas.push(word.to_string());
    if possible_lemmas.len() == 1 {
        return possible_lemmas;
    }
    let selected: Vec<String> = possible_lemmas
        .iter()
        .filter(|l| index.contains(*l))
        .cloned()
        .collect();
    if !selected.is_empty() {
        selected
    } else {
        possible_lemmas
    }
}

/// `lemmatize_num`: exact table, then dot/comma normalization
/// (1.000,5 -> 1000.5).
fn es_lemmatize_num(word: &str, tables: &LemmaTables) -> Vec<String> {
    for (old, new) in tables.rules_for("num") {
        if word == old {
            return vec![new];
        }
    }
    let mut word = word.to_string();
    let first_part = word.split(',').next().unwrap_or("").to_string();
    // r"(\.)([0-9]{3})$" on the pre-comma part: thousands dot
    if ends_with_dot_plus_3_digits(&first_part) {
        word = word.replace('.', "");
    }
    word = word.replace(',', ".");
    vec![word]
}

/// `re.search(r"(\.)([0-9]{3})$", s)` — a dot followed by exactly three
/// digits at the end.
fn ends_with_dot_plus_3_digits(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 4 && b[b.len() - 4] == b'.' && b[b.len() - 3..].iter().all(u8::is_ascii_digit)
}

/// `lemmatize_verb` (+ `lemmatize_verb_pron` for clitic pronouns).
fn es_lemmatize_verb(
    word: &str,
    features: &std::collections::HashSet<String>,
    rule: Option<&str>,
    index: &std::collections::HashSet<String>,
    tables: &LemmaTables,
) -> Vec<String> {
    if features.contains("PronType=Prs") {
        return es_lemmatize_verb_pron(word, features, index, tables);
    }
    let mut possible_lemmas = Vec::new();
    let rule_name = rule.unwrap_or("");
    for (old, new) in tables.rules_for(rule_name) {
        if let Some(prefix) = word.strip_suffix(old.as_str()) {
            let possible_lemma = format!("{prefix}{new}");
            if possible_lemma != word {
                possible_lemmas.push(possible_lemma);
            }
        }
    }
    let mut selected: Vec<String> = possible_lemmas
        .iter()
        .filter(|l| index.contains(*l))
        .cloned()
        .collect();
    if selected.is_empty() {
        // vocalic alternation rules, re-checked against the index
        for lemma in &possible_lemmas {
            for (old, new) in tables.rules_for("voc_alt_1") {
                if lemma.contains(old.as_str()) {
                    // per-character replacement at every match position
                    for (i, ch) in lemma.char_indices() {
                        if ch.to_string() == *old {
                            let voc_alt_lemma =
                                format!("{}{}{}", &lemma[..i], new, &lemma[i + ch.len_utf8()..]);
                            if index.contains(&voc_alt_lemma) {
                                selected.push(voc_alt_lemma);
                            }
                        }
                    }
                }
            }
            for (old, new) in tables.rules_for("voc_alt_2") {
                if lemma.contains(old.as_str()) {
                    // replace FIRST occurrence only
                    let voc_alt_lemma = lemma.replacen(old.as_str(), &new, 1);
                    if index.contains(&voc_alt_lemma) {
                        selected.push(voc_alt_lemma);
                    }
                }
            }
        }
    }
    // accent-loss candidates, e.g. amplían -> ampliar (extend possible
    // AFTER selected was fixed, like the Python order)
    let mut additional = Vec::new();
    for possible_lemma in &possible_lemmas {
        for (old, new) in tables.rules_for("accents") {
            additional.push(possible_lemma.replace(old.as_str(), &new));
        }
    }
    possible_lemmas.extend(additional);
    if !selected.is_empty() {
        return selected;
    }
    if !possible_lemmas.is_empty() {
        return possible_lemmas;
    }
    vec![word.to_string()]
}

/// `lemmatize_verb_pron`: strip enclitic pronouns (me/te/se/la/le/lo/los/
/// las/les/nos/os), accent-strip the verb, re-lemmatize verb + each pronoun
/// and join with spaces.
fn es_lemmatize_verb_pron(
    word: &str,
    features: &std::collections::HashSet<String>,
    index: &std::collections::HashSet<String>,
    tables: &LemmaTables,
) -> Vec<String> {
    // ^(.*?)([mts]e|l[aeo]s?|n?os)$ — leftmost-shortest verb + pron suffix
    let mut prons: Vec<String> = Vec::new();
    let mut verb = word.to_string();
    loop {
        let Some((stem, pron)) = split_es_clitic(&verb) else {
            break;
        };
        if prons.len() > 3 {
            break;
        }
        verb = stem;
        prons.insert(0, pron);
    }
    for (old, new) in tables.rules_for("accents") {
        verb = verb.replace(old.as_str(), &new);
    }
    let verb_lemma = match tables.exc_for("verb", &verb) {
        Some(exc) => exc[0].clone(),
        None => {
            let rule = select_rule_es("verb", features, tables);
            let mut feats = features.clone();
            feats.remove("PronType=Prs");
            es_lemmatize_verb(&verb, &feats, rule.as_deref(), index, tables)
                .first()
                .cloned()
                .unwrap_or_else(|| verb.clone())
        }
    };
    let pron_lemmas: Vec<String> = prons
        .iter()
        .map(|pron| match tables.exc_for("pron", pron) {
            Some(exc) => exc[0].clone(),
            None => {
                // Python computes select_rule("pron", features) here too, but
                // lemmatize_pron never reads the rule argument.
                es_lemmatize_det_pron(pron, index, tables, false)
                    .first()
                    .cloned()
                    .unwrap_or_else(|| pron.clone())
            }
        })
        .collect();
    vec![format!("{verb_lemma} {}", pron_lemmas.join(" "))]
}

/// `re.search(r"^(.*?)([mts]e|l[aeo]s?|n?os)$", word)` — returns (stem,
/// pron) when the word ends in a clitic pronoun. Leftmost-shortest match:
/// the stem is the shortest prefix that leaves a pron suffix, scanning the
/// possible suffixes at every position like the anchored regex.
fn split_es_clitic(word: &str) -> Option<(String, String)> {
    let chars: Vec<(usize, char)> = word.char_indices().collect();
    // regex `^(.*?)([mts]e|l[aeo]s?|n?os)$`: the engine tries the SHORTEST
    // stem first; at each split the WHOLE suffix must equal one alternation.
    for split in 0..chars.len() {
        let suffix = &word[chars[split].0..];
        let matched = if suffix == "me" || suffix == "te" || suffix == "se" {
            // [mts]e
            Some(suffix.to_string())
        } else if suffix == "la" || suffix == "le" || suffix == "lo"
            || suffix == "las" || suffix == "les" || suffix == "los"
        {
            // l[aeo]s?
            Some(suffix.to_string())
        } else if suffix == "nos" || suffix == "os" {
            // n?os
            Some(suffix.to_string())
        } else {
            None
        };
        if let Some(pron) = matched {
            return Some((word[..chars[split].0].to_string(), pron));
        }
    }
    None
}

/// Python `str.isalpha()`.
fn is_alpha(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphabetic())
}

/// `list(dict.fromkeys(xs))` in place.
fn dedup_preserve_order(xs: &mut Vec<String>) {
    let mut seen = std::collections::HashSet::new();
    xs.retain(|x| seen.insert(x.clone()));
}

/// Base `Lemmatizer.lookup_lemmatize`: table.get(token.text, token.text),
/// string values wrap into a single-element list.
fn lookup_candidates(text: &str, tables: &LemmaTables) -> Vec<String> {
    match tables.lookup.get(&spacy_strings::get_string_id(text)) {
        Some(lemmas) => lemmas.clone(),
        None => vec![text.to_string()],
    }
}
