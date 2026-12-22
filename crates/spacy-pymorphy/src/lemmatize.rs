//! Port of the pymorphy3 branch of `spacy/lang/ru/lemmatizer.py`
//! (`RussianLemmatizer`, inherited unchanged by `UkrainianLemmatizer`) —
//! the code path spaCy's `Lemmatizer` with `mode = "pymorphy3"` dispatches
//! to (`pymorphy3_lemmatize` -> `_pymorphy_lemmatize` /
//! `_pymorphy_lookup_lemmatize`), plus `oc2ud`.
//!
//! spaCy applies `lemmatize(token)[0]` to the token, so candidate ORDER is
//! load-bearing: normal forms are deduplicated in parse order
//! (`dict.fromkeys`).

use std::collections::HashMap;
use std::collections::HashSet;

use crate::analyzer::PymorphyAnalyzer;
use crate::Parse;

const PUNCT_RULES: [(&str, &str); 2] = [("«", "\""), ("»", "\"")];

const POS_FILTER_POS: [&str; 7] = ["ADJ", "DET", "NOUN", "NUM", "PRON", "PROPN", "VERB"];

/// oc2ud's gram_map, kept in Python `sorted(gram_map.items())` order —
/// that order decides which category wins when a gram appears in several
/// maps (e.g. "COMP" is both Degree:Cmp and _POS:ADJ; "_POS" sorts last).
static GRAM_MAP: [(&str, &[(&str, &str)]); 15] = [
    ("Abbr", &[("Abbr", "Yes")]),
    ("Animacy", &[("anim", "Anim"), ("inan", "Inan")]),
    ("Aspect", &[("impf", "Imp"), ("perf", "Perf")]),
    (
        "Case",
        &[
            ("ablt", "Ins"),
            ("accs", "Acc"),
            ("datv", "Dat"),
            ("gen1", "Gen"),
            ("gen2", "Gen"),
            ("gent", "Gen"),
            ("loc2", "Loc"),
            ("loct", "Loc"),
            ("nomn", "Nom"),
            ("voct", "Voc"),
        ],
    ),
    ("Degree", &[("COMP", "Cmp"), ("Supr", "Sup")]),
    ("Gender", &[("femn", "Fem"), ("masc", "Masc"), ("neut", "Neut")]),
    ("Mood", &[("impr", "Imp"), ("indc", "Ind")]),
    ("NumForm", &[("NUMB", "Digit")]),
    (
        "Number",
        &[("plur", "Plur"), ("sing", "Sing")],
    ),
    (
        "Person",
        &[("1per", "1"), ("2per", "2"), ("3per", "3"), ("excl", "2"), ("incl", "1")],
    ),
    ("Tense", &[("futr", "Fut"), ("past", "Past"), ("pres", "Pres")]),
    ("Variant", &[("ADJS", "Brev"), ("PRTS", "Brev")]),
    (
        "VerbForm",
        &[("GRND", "Conv"), ("INFN", "Inf"), ("PRTF", "Part"), ("PRTS", "Part"), ("VERB", "Fin")],
    ),
    ("Voice", &[("actv", "Act"), ("pssv", "Pass")]),
    (
        "_POS",
        &[
            ("ADJF", "ADJ"),
            ("ADJS", "ADJ"),
            ("ADVB", "ADV"),
            ("Apro", "DET"),
            ("COMP", "ADJ"),
            ("CONJ", "CCONJ"),
            ("GRND", "VERB"),
            ("INFN", "VERB"),
            ("INTJ", "INTJ"),
            ("NOUN", "NOUN"),
            ("NPRO", "PRON"),
            ("NUMR", "NUM"),
            ("NUMB", "NUM"),
            ("PNCT", "PUNCT"),
            ("PRCL", "PART"),
            ("PREP", "ADP"),
            ("PRTF", "VERB"),
            ("PRTS", "VERB"),
            ("VERB", "VERB"),
        ],
    ),
];

/// `spacy.lang.ru.lemmatizer.oc2ud` — returns (UD POS, morph features).
/// The unmatched-grammeme fixups (Name/Patr/Surn/Geox/Orgn -> PROPN, Auxt ->
/// AUX, Pltm -> Number=Ptan) run in set-pop order in Python; those specials
/// never co-occur in real tags, so insertion order is used here.
pub fn oc2ud(oc_tag: &str) -> (String, Vec<(String, String)>) {
    let mut pos = "X".to_string();
    let mut morphology: Vec<(String, String)> = Vec::new();
    let mut unmatched: Vec<&str> = Vec::new();
    let joined = oc_tag.replace(' ', ",");
    let grams: Vec<&str> = joined.split(',').collect();
    for gram in grams {
        let mut matched = false;
        for (categ, gmap) in GRAM_MAP.iter() {
            if let Some((_, ud)) = gmap.iter().find(|(g, _)| *g == gram) {
                matched = true;
                if *categ == "_POS" {
                    pos = ud.to_string();
                } else {
                    let value = ud.to_string();
                    if let Some(slot) = morphology.iter_mut().find(|(c, _)| c == categ) {
                        slot.1 = value;
                    } else {
                        morphology.push((categ.to_string(), value));
                    }
                }
            }
        }
        if !matched {
            if !unmatched.contains(&gram) {
                unmatched.push(gram);
            }
        }
    }
    for gram in unmatched {
        match gram {
            "Name" | "Patr" | "Surn" | "Geox" | "Orgn" => pos = "PROPN".to_string(),
            "Auxt" => pos = "AUX".to_string(),
            "Pltm" => {
                if let Some(slot) = morphology.iter_mut().find(|(c, _)| c == "Number") {
                    slot.1 = "Ptan".to_string();
                } else {
                    morphology.push(("Number".to_string(), "Ptan".to_string()));
                }
            }
            _ => {}
        }
    }
    (pos, morphology)
}

/// Parse a spaCy canonical morph string ("Case=Gen|Number=Sing") into
/// feature pairs (the `token.morph.to_dict()` input of the lemmatizer).
fn parse_morph_features(morph: &str) -> Vec<(String, String)> {
    if morph.is_empty() {
        return Vec::new();
    }
    morph
        .split('|')
        .filter(|kv| !kv.is_empty())
        .map(|kv| match kv.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (kv.to_string(), String::new()),
        })
        .collect()
}

impl PymorphyAnalyzer {
    /// `RussianLemmatizer.pymorphy3_lemmatize(token)` — candidate lemmas for
    /// one token; spaCy assigns the FIRST candidate.
    ///
    /// * `text` — token text
    /// * `univ_pos` — `token.pos_` (uppercase UD POS, "" when unset)
    /// * `morph` — canonical morph features string ("" when unset)
    pub fn pymorphy3_lemmatize_candidates(
        &self,
        text: &str,
        univ_pos: &str,
        morph: &str,
    ) -> Vec<String> {
        if univ_pos == "PUNCT" {
            return vec![punct_rule(text).to_string()];
        }
        if !POS_FILTER_POS.contains(&univ_pos) {
            return self.pymorphy_lookup_lemmatize(text);
        }

        let analyses = self.parse(text);
        let mut filtered: Vec<&Parse> = analyses.iter().filter(|a| a.is_known).collect();

        // POS match via oc2ud (NOUN/PROPN interchangeable, PRON -> DET)
        filtered.retain(|analysis| {
            let analysis_pos = oc2ud(&analysis.tag).0;
            analysis_pos == univ_pos
                || (analysis_pos == "NOUN" || analysis_pos == "PROPN")
                    && (univ_pos == "NOUN" || univ_pos == "PROPN")
                || analysis_pos == "PRON" && univ_pos == "DET"
        });

        if filtered.is_empty() {
            return vec![text.to_lowercase()];
        }

        let morphology = parse_morph_features(morph);
        let has_pos_only = morphology.len() == 1 && morphology.iter().any(|(k, _)| k == "POS");
        if morphology.is_empty() || has_pos_only {
            return dedup_normal_forms(&filtered);
        }

        let features_to_compare: &[&str] = match univ_pos {
            "ADJ" | "DET" | "NOUN" | "PROPN" => &["Case", "Number", "Gender"],
            "NUM" => &["Case", "Gender"],
            "PRON" => &["Case", "Number", "Gender", "Person"],
            _ => &["Aspect", "Gender", "Mood", "Number", "Tense", "VerbForm", "Voice"], // VERB
        };

        let mut feature_filtered: Vec<&Parse> = Vec::new();
        for analysis in &filtered {
            let (_, analysis_morph) = oc2ud(&analysis.tag);
            let mut matches = true;
            for feature in features_to_compare {
                let feat_tag = analysis_morph
                    .iter()
                    .find(|(k, _)| k == feature)
                    .map(|(_, v)| v.as_str());
                let feat_input = morphology
                    .iter()
                    .find(|(k, _)| k == feature)
                    .map(|(_, v)| v.as_str());
                if let (Some(inp), Some(an)) = (feat_input, feat_tag) {
                    if !inp.eq_ignore_ascii_case(an) {
                        matches = false;
                        break;
                    }
                }
            }
            if matches {
                feature_filtered.push(analysis);
            }
        }

        if feature_filtered.is_empty() {
            return vec![text.to_lowercase()];
        }
        dedup_normal_forms(&feature_filtered)
    }

    /// `RussianLemmatizer._pymorphy_lookup_lemmatize` — unique-normal-form
    /// shortcut used for POS classes pymorphy can't confidently lemmatize.
    pub fn pymorphy_lookup_lemmatize(&self, text: &str) -> Vec<String> {
        let analyses = self.parse(text);
        let normal_forms: HashSet<&str> =
            analyses.iter().map(|a| a.normal_form.as_str()).collect();
        if normal_forms.len() == 1 {
            vec![analyses[0].normal_form.clone()]
        } else {
            vec![text.to_string()]
        }
    }
}

fn punct_rule(text: &str) -> &str {
    for (from, to) in PUNCT_RULES {
        if text == from {
            return to;
        }
    }
    text
}

/// `list(dict.fromkeys([a.normal_form for a in analyses]))` — dedup in order.
fn dedup_normal_forms(analyses: &[&Parse]) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for a in analyses {
        if seen.insert(a.normal_form.as_str()) {
            out.push(a.normal_form.clone());
        }
    }
    out
}

/// Convenience wrapper used by tests and callers with a morph feature map.
pub fn feature_map(morphology: &[(String, String)]) -> HashMap<&str, &str> {
    morphology
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}
