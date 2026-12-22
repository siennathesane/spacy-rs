//! Attribute ID table (port of `spacy/attrs.pyx` `IDS`) and the per-token
//! attribute value resolution used by the matchers.
//!
//! `attr_id_t` in attrs.pxd shares the symbol-table numbering
//! (`symbols.pyx`), so all IDs resolve through `spacy-strings`' symbol table:
//! NULL_ATTR=0, IS_ALPHA=1 .. IS_CURRENCY=18, FLAG19..FLAG63, ID=64,
//! ORTH=65, LOWER=66, NORM=67, SHAPE=68, PREFIX=69, SUFFIX=70, LENGTH=71,
//! CLUSTER=72, LEMMA=73, POS=74, TAG=75, DEP=76, ENT_IOB=77, ENT_TYPE=78,
//! HEAD=79, SENT_START=80, SPACY=81, PROB=82, LANG=83, ENT_KB_ID=448? (via
//! symbols), MORPH=462, ENT_ID=464, IDX=464+ — resolved at runtime, never
//! hardcoded here.
#![allow(non_snake_case)] // ids::IS_ALPHA etc. mirror the Python attr names.

use spacy_core::{Doc, HashT};
use spacy_strings::symbol_id;

/// Port of the `IDS` dict keys from `spacy/attrs.pyx` (name → symbol ID).
/// `IDS` is the table `matcher._get_attr_values` consults; names absent from
/// it (e.g. `LOWER_`, `OP`) resolve to `None` and raise E152.
pub const IDS: &[&str] = &[
    "",
    "IS_ALPHA",
    "IS_ASCII",
    "IS_DIGIT",
    "IS_LOWER",
    "IS_PUNCT",
    "IS_SPACE",
    "IS_TITLE",
    "IS_UPPER",
    "LIKE_URL",
    "LIKE_NUM",
    "LIKE_EMAIL",
    "IS_STOP",
    "IS_OOV_DEPRECATED",
    "IS_BRACKET",
    "IS_QUOTE",
    "IS_LEFT_PUNCT",
    "IS_RIGHT_PUNCT",
    "IS_CURRENCY",
    "FLAG19",
    "FLAG20",
    "FLAG21",
    "FLAG22",
    "FLAG23",
    "FLAG24",
    "FLAG25",
    "FLAG26",
    "FLAG27",
    "FLAG28",
    "FLAG29",
    "FLAG30",
    "FLAG31",
    "FLAG32",
    "FLAG33",
    "FLAG34",
    "FLAG35",
    "FLAG36",
    "FLAG37",
    "FLAG38",
    "FLAG39",
    "FLAG40",
    "FLAG41",
    "FLAG42",
    "FLAG43",
    "FLAG44",
    "FLAG45",
    "FLAG46",
    "FLAG47",
    "FLAG48",
    "FLAG49",
    "FLAG50",
    "FLAG51",
    "FLAG52",
    "FLAG53",
    "FLAG54",
    "FLAG55",
    "FLAG56",
    "FLAG57",
    "FLAG58",
    "FLAG59",
    "FLAG60",
    "FLAG61",
    "FLAG62",
    "FLAG63",
    "ID",
    "ORTH",
    "LOWER",
    "NORM",
    "SHAPE",
    "PREFIX",
    "SUFFIX",
    "LENGTH",
    "CLUSTER",
    "LEMMA",
    "POS",
    "TAG",
    "DEP",
    "ENT_IOB",
    "ENT_TYPE",
    "ENT_ID",
    "ENT_KB_ID",
    "HEAD",
    "SENT_START",
    "SPACY",
    "LANG",
    "MORPH",
    "IDX",
];

/// Port of `attrs.intify_attr`: resolve an attribute name (already uppercased
/// by the caller where Python does so) to its ID; `None` when unknown.
pub fn attr_id(name: &str) -> Option<HashT> {
    if name.is_empty() {
        return symbol_id("");
    }
    symbol_id(name)
}

/// Symbol IDs used by the port, resolved once.
pub mod ids {
    use spacy_strings::symbol_id;
    use std::sync::OnceLock;

    type HashT = spacy_strings::HashT;

    fn lookup(name: &str) -> HashT {
        symbol_id(name).unwrap_or_else(|| panic!("symbol {name} missing"))
    }

    macro_rules! ids {
        ($($const:ident = $name:literal),* $(,)?) => {
            $(pub fn $const() -> HashT {
                static ID: OnceLock<HashT> = OnceLock::new();
                *ID.get_or_init(|| lookup($name))
            })*
        };
    }

    ids! {
        NULL_ATTR = "",
        IS_ALPHA = "IS_ALPHA",
        IS_ASCII = "IS_ASCII",
        IS_DIGIT = "IS_DIGIT",
        IS_LOWER = "IS_LOWER",
        IS_PUNCT = "IS_PUNCT",
        IS_SPACE = "IS_SPACE",
        IS_TITLE = "IS_TITLE",
        IS_UPPER = "IS_UPPER",
        LIKE_URL = "LIKE_URL",
        LIKE_NUM = "LIKE_NUM",
        LIKE_EMAIL = "LIKE_EMAIL",
        IS_STOP = "IS_STOP",
        IS_BRACKET = "IS_BRACKET",
        IS_QUOTE = "IS_QUOTE",
        IS_LEFT_PUNCT = "IS_LEFT_PUNCT",
        IS_RIGHT_PUNCT = "IS_RIGHT_PUNCT",
        IS_CURRENCY = "IS_CURRENCY",
        ID = "ID",
        ORTH = "ORTH",
        LOWER = "LOWER",
        NORM = "NORM",
        SHAPE = "SHAPE",
        PREFIX = "PREFIX",
        SUFFIX = "SUFFIX",
        LENGTH = "LENGTH",
        LEMMA = "LEMMA",
        POS = "POS",
        TAG = "TAG",
        DEP = "DEP",
        ENT_IOB = "ENT_IOB",
        ENT_TYPE = "ENT_TYPE",
        ENT_ID = "ENT_ID",
        ENT_KB_ID = "ENT_KB_ID",
        HEAD = "HEAD",
        SENT_START = "SENT_START",
        SPACY = "SPACY",
        LANG = "LANG",
        MORPH = "MORPH",
        IDX = "IDX",
    }
}

/// `Token.iob_strings()` — index == `TokenC.ent_iob`.
pub const IOB_STRINGS: [&str; 4] = ["", "I", "O", "B"];

/// Port of `token.pxd::Token.get_struct_attr` (the raw accessor PhraseMatcher
/// uses). Flag attrs (id < 64) read the lexeme flag bitfield; structured attrs
/// read TokenC fields; the rest delegate to the lexeme (`lexeme.pxd
/// get_struct_attr`), where `ID` is the vector rank and unknown attrs are 0.
///
/// Note `SENT_START` here is the raw tri-state (-1/0/1 wrapped), unlike the
/// matcher variant below which collapses it to a bool.
pub fn token_struct_attr(doc: &Doc, i: usize, attr: HashT) -> HashT {
    let lex = doc.vocab.get_lexeme(doc.words[i]);
    if attr < 64 {
        return lexeme_flag(&lex, attr) as HashT;
    }
    if attr == ids::LEMMA() {
        return doc.lemmas[i];
    }
    if attr == ids::NORM() {
        // token.norm == 0 → lex.norm
        let norm = doc.norms_override[i];
        return if norm == 0 { lex.norm } else { norm };
    }
    if attr == ids::POS() {
        return doc.pos[i];
    }
    if attr == ids::TAG() {
        return doc.tags[i];
    }
    if attr == ids::MORPH() {
        return doc.morphs[i];
    }
    if attr == ids::DEP() {
        return doc.deps[i];
    }
    if attr == ids::HEAD() {
        // TokenC.head stores the relative offset.
        return (doc.heads[i] as isize - i as isize) as HashT;
    }
    if attr == ids::SPACY() {
        return doc.spaces[i] as HashT;
    }
    if attr == ids::ENT_IOB() {
        return doc.ent_iob(i) as HashT;
    }
    if attr == ids::ENT_TYPE() {
        return doc.ent_type(i);
    }
    if attr == ids::ENT_ID() {
        return 0; // ent_id is not ported (always unset)
    }
    if attr == ids::ENT_KB_ID() {
        return doc.token(i).ent_kb_id();
    }
    if attr == ids::SENT_START() {
        // raw tri-state (-1/0/1), wrapped like the C int8_t
        return match doc.is_sent_start(i) {
            None => 0,
            Some(true) => 1,
            Some(false) => (-1i64) as HashT,
        };
    }
    lexeme_struct_attr(&lex, attr)
}

/// Port of `doc.pyx::get_token_attr_for_matcher` + `get_token_attr`: same
/// mapping as `token_struct_attr`, except `SENT_START` collapses to a
/// boolean (`token.sent_start == 1`). This is the accessor the Matcher uses.
pub fn token_matcher_attr(doc: &Doc, i: usize, attr: HashT) -> HashT {
    if attr == ids::SENT_START() {
        return (doc.is_sent_start(i) == Some(true)) as HashT;
    }
    token_struct_attr(doc, i, attr)
}

fn lexeme_flag(lex: &spacy_core::Lexeme, attr: HashT) -> bool {
    let f = &lex.flags;
    match attr {
        1 => f.is_alpha,
        2 => f.is_ascii,
        3 => f.is_digit,
        4 => f.is_lower,
        5 => f.is_punct,
        6 => f.is_space,
        7 => f.is_title,
        8 => f.is_upper,
        9 => f.like_url,
        10 => f.like_num,
        11 => f.like_email,
        12 => f.is_stop,
        // IS_OOV_DEPRECATED (13): flag 13 is unused by the derivation; never set.
        13 => false,
        14 => f.is_bracket,
        15 => f.is_quote,
        16 => f.is_left_punct,
        17 => f.is_right_punct,
        18 => f.is_currency,
        // FLAG19..63 and NULL_ATTR (0): no setter in the inference derivation.
        _ => false,
    }
}

/// Port of `lexeme.pxd::get_struct_attr` (non-flag attrs).
fn lexeme_struct_attr(lex: &spacy_core::Lexeme, attr: HashT) -> HashT {
    if attr == ids::ID() {
        return lex.rank;
    }
    if attr == ids::ORTH() {
        return lex.orth;
    }
    if attr == ids::LOWER() {
        return lex.lower;
    }
    if attr == ids::NORM() {
        return lex.norm;
    }
    if attr == ids::SHAPE() {
        return lex.shape;
    }
    if attr == ids::PREFIX() {
        return lex.prefix;
    }
    if attr == ids::SUFFIX() {
        return lex.suffix;
    }
    if attr == ids::LENGTH() {
        return lex.length as HashT;
    }
    if attr == ids::LANG() {
        return lex.lang;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn symbol_backed_ids() {
        assert_eq!(ids::ORTH(), 65);
        assert_eq!(ids::LOWER(), 66);
        assert_eq!(ids::NORM(), 67);
        assert_eq!(ids::LENGTH(), 71);
        assert_eq!(ids::LEMMA(), 73);
        assert_eq!(ids::POS(), 74);
        assert_eq!(ids::TAG(), 75);
        assert_eq!(ids::DEP(), 76);
        assert_eq!(ids::MORPH(), symbol_id("MORPH").unwrap());
        assert_eq!(ids::NULL_ATTR(), 0);
        assert_eq!(attr_id("LOWER_"), None);
        assert_eq!(attr_id("ORTH"), Some(ids::ORTH()));
    }

    #[test]
    fn token_attr_resolution() {
        let vocab = Arc::new(spacy_core::Vocab::default());
        let doc = spacy_core::Doc::from_words_spaces(&vocab, &["Hi", "!"], &[false, false]);
        // matcher variant of SENT_START: token 0 is a start by construction
        assert_eq!(token_matcher_attr(&doc, 0, ids::SENT_START()), 1);
        assert_eq!(token_matcher_attr(&doc, 1, ids::SENT_START()), 0);
        // raw tri-state: unset is 0, not bool
        assert_eq!(token_struct_attr(&doc, 1, ids::SENT_START()), 0);
        // LENGTH: "Hi" has 2 chars
        assert_eq!(token_matcher_attr(&doc, 0, ids::LENGTH()), 2);
        // LOWER resolves through the lexeme
        let lower = token_matcher_attr(&doc, 0, ids::LOWER());
        assert_eq!(vocab.strings.get(lower).unwrap(), "hi");
        // flags: "Hi" is mixed-case → IS_UPPER and IS_LOWER both false
        assert_eq!(token_matcher_attr(&doc, 0, ids::IS_UPPER()), 0);
        assert_eq!(token_matcher_attr(&doc, 0, ids::IS_LOWER()), 0);
        assert_eq!(token_matcher_attr(&doc, 1, ids::IS_PUNCT()), 1);
        // NULL_ATTR (0) → flag bit 0, never set → 0 (this is why {} matches any token)
        assert_eq!(token_matcher_attr(&doc, 0, 0), 0);
    }
}
