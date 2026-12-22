//! Port of `pymorphy3.tagset.OpencorporaTag` — only the parts the parse path
//! and the spaCy lemmatizer touch: grammeme access, `is_productive`,
//! `_is_unknown`, and the category sets used by the hyphenated-words unit's
//! similarity features.

use std::collections::HashSet;
use std::sync::Arc;

/// `OpencorporaTag.PARTS_OF_SPEECH`
pub const PARTS_OF_SPEECH: [&str; 17] = [
    "NOUN", "ADJF", "ADJS", "COMP", "VERB", "INFN", "PRTF", "PRTS", "GRND", "NUMR", "ADVB",
    "NPRO", "PRED", "PREP", "CONJ", "PRCL", "INTJ",
];

/// `OpencorporaTag._NON_PRODUCTIVE_GRAMMEMES`
const NON_PRODUCTIVE_GRAMMEMES: [&str; 8] = ["NUMR", "NPRO", "PRED", "PREP", "CONJ", "PRCL", "INTJ", "Apro"];

/// `Tag.PARTS_OF_SPEECH | Tag.NUMBERS | Tag.CASES | Tag.PERSONS | Tag.TENSES`
/// (`HyphenatedWordsAnalyzer._FEATURE_GRAMMEMES`).
pub const FEATURE_GRAMMEMES: &[&str] = &[
    // PARTS_OF_SPEECH
    "NOUN", "ADJF", "ADJS", "COMP", "VERB", "INFN", "PRTF", "PRTS", "GRND", "NUMR", "ADVB", "NPRO",
    "PRED", "PREP", "CONJ", "PRCL", "INTJ",
    // NUMBERS
    "sing", "plur",
    // CASES
    "nomn", "gent", "datv", "accs", "ablt", "loct", "voct", "gen1", "gen2", "acc2", "loc1", "loc2",
    // PERSONS
    "1per", "2per", "3per",
    // TENSES
    "pres", "past", "futr",
];

/// A parsed OpenCorpora tag. Grammemes keep the order of the gramtab string
/// (Python hashes the ordered tuple); tag identity for seen-set dedup is the
/// tag string itself.
#[derive(Debug, Clone)]
pub struct Tag {
    pub str_: String,
    /// `tag.replace(' ', ',', 1).split(',')` — first whitespace becomes a comma.
    pub grammemes: Vec<Arc<str>>,
    pos: Arc<str>,
}

impl Tag {
    pub fn parse(tag: &str) -> Tag {
        let replaced = match tag.find(' ') {
            Some(idx) => {
                let mut s = String::with_capacity(tag.len());
                s.push_str(&tag[..idx]);
                s.push(',');
                s.push_str(&tag[idx + 1..]);
                s
            }
            None => tag.to_string(),
        };
        let grammemes: Vec<Arc<str>> = replaced.split(',').map(Arc::from).collect();
        let pos = grammemes[0].clone();
        Tag {
            str_: tag.to_string(),
            grammemes,
            pos,
        }
    }

    pub fn pos(&self) -> &str {
        &self.pos
    }

    /// `grammeme in tag`
    pub fn contains(&self, grammeme: &str) -> bool {
        self.grammemes.iter().any(|g| &**g == grammeme)
    }

    /// `tag.is_productive()`
    pub fn is_productive(&self) -> bool {
        !self
            .grammemes
            .iter()
            .any(|g| NON_PRODUCTIVE_GRAMMEMES.contains(&&**g))
    }

    /// `tag._is_unknown()` — POS not in PARTS_OF_SPEECH (NUMB, LATN, ROMN,
    /// UNKN, PNCT, ...).
    pub fn is_unknown(&self) -> bool {
        !PARTS_OF_SPEECH.contains(&&*self.pos)
    }

    /// frozenset of grammemes.
    pub fn grammeme_set(&self) -> HashSet<Arc<str>> {
        self.grammemes.iter().cloned().collect()
    }

    /// `HyphenatedWordsAnalyzer._similarity_features`: grammemes restricted
    /// to the feature categories with gen1/loc1 normalized to gent/loct.
    pub fn similarity_features(&self) -> HashSet<Arc<str>> {
        let mut out = HashSet::new();
        for g in &self.grammemes {
            if FEATURE_GRAMMEMES.contains(&&**g) {
                let normalized = match &**g {
                    "gen1" => "gent",
                    "loc1" => "loct",
                    other => other,
                };
                out.insert(Arc::from(normalized));
            }
        }
        out
    }
}

impl PartialEq for Tag {
    /// Python `__eq__`: ordered grammemes tuple equality.
    fn eq(&self, other: &Self) -> bool {
        self.grammemes == other.grammemes
    }
}
