//! Port of `spacy/vocab.pyx` (inference parts), `spacy/lexeme.pyx` (LexemeC
//! layout + flags), and the lexeme attribute derivation from
//! `spacy/lang/lex_attrs.py`.

use std::collections::HashSet;
use std::sync::Arc;

use spacy_strings::{get_string_id, HashT, StringStore};

use crate::lex_attrs;
use crate::lex_attrs_data::BASE_NORMS;
use crate::morphology::Morphology;

/// Port of `spacy.lexeme.OOV_RANK` (UINT64_MAX): the vector rank of any word
/// when the vocab has no vectors (en_core_web_sm ships none).
pub const OOV_RANK: u64 = 0xffff_ffff_ffff_ffff;

/// Lookup tables (lexeme_norm, lemmatizer lookups, ...). Serialization
/// formats follow `spacy/lookups.py` (`Table` keyed by `get_string_id`, i.e.
/// by string hash — string keys are hashed on insert via `get_string_id`).
#[derive(Debug, Default, Clone)]
pub struct Lookups {
    pub tables: std::collections::HashMap<String, std::collections::HashMap<HashT, String>>,
}

impl Lookups {
    pub fn get_table(&self, name: &str) -> Option<&std::collections::HashMap<HashT, String>> {
        self.tables.get(name)
    }

    /// Port of `Lookups.add_table` + `Table.__setitem__` hashing semantics:
    /// string keys are converted with `get_string_id` (so "" → 0 and reserved
    /// symbol names → their symbol IDs, like `spacy.strings.get_string_id`).
    pub fn add_table(&mut self, name: &str, table: std::collections::HashMap<String, String>) {
        let hashed: std::collections::HashMap<HashT, String> = table
            .into_iter()
            .map(|(k, v)| (get_string_id(&k), v))
            .collect();
        self.tables.insert(name.to_string(), hashed);
    }

    /// Load a table from JSON of the form `{hash_or_string: value}`. Integer
    /// keys are taken verbatim (the model's lookups.bin stores hashes);
    /// string keys are hashed like `Table.__setitem__` does.
    pub fn load_json(&mut self, name: &str, bytes: &[u8]) -> crate::Result<()> {
        let raw: std::collections::HashMap<String, String> = serde_json::from_slice(bytes)?;
        let mut hashed = std::collections::HashMap::new();
        for (k, v) in raw {
            let key = if k.chars().all(|c| c.is_ascii_digit()) {
                k.parse::<HashT>().map_err(|e| crate::Error::Json(e.to_string()))?
            } else {
                get_string_id(&k)
            };
            hashed.insert(key, v);
        }
        self.tables.insert(name.to_string(), hashed);
        Ok(())
    }
}

/// Port of `spacy.vocab.Vocab` (inference parts). Interning and lexeme
/// creation happen through shared references during processing, so
/// write-once maps with interior mutability are used (append-only semantics).
#[derive(Debug)]
pub struct Vocab {
    pub strings: StringStore,
    pub lexemes: elsa::sync::FrozenMap<HashT, Box<Lexeme>>,
    pub morphology: Morphology,
    pub lookups: Lookups,
    pub lang: String,
    /// Stop words used by the `is_stop` lexeme flag (`string.lower() in
    /// stops`, port of `lex_attrs.is_stop` with the model's stop set).
    pub stop_words: HashSet<String>,
}

impl Vocab {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Intern `s` and return its id (`Vocab.strings.add`).
    pub fn intern(&self, s: &str) -> HashT {
        self.strings.add(s)
    }

    /// Port of `Vocab.get`: look up (or derive) the lexeme for a string.
    /// The empty string maps to `EMPTY_LEXEME` (all zeros).
    pub fn get(&self, s: &str) -> Lexeme {
        let orth = self.strings.add(s);
        self.get_by_orth(orth)
    }

    /// Port of `Vocab.get_by_orth`.
    pub fn get_by_orth(&self, orth: HashT) -> Lexeme {
        if orth == 0 {
            return Lexeme::empty();
        }
        self.get_lexeme(orth)
    }

    /// Returns the lexeme for an orth hash, deriving one on miss exactly like
    /// `Vocab._new_lexeme` (flags, lower, norm, shape, prefix, suffix, lang).
    /// orth 0 returns the zeroed `EMPTY_LEXEME` and is not stored.
    pub fn get_lexeme(&self, orth: HashT) -> Lexeme {
        if orth == 0 {
            return Lexeme::empty();
        }
        if let Some(lx) = self.lexemes.get(&orth) {
            return lx.clone();
        }
        let s = match self.strings.get(orth) {
            Some(s) => s.to_string(),
            None => panic!("E018: hash {orth} not in string store"),
        };
        let lx = derive_lexeme(self, &s, orth);
        self.lexemes.insert(orth, Box::new(lx.clone()));
        lx
    }
}

impl Default for Vocab {
    fn default() -> Self {
        Self {
            strings: StringStore::new(),
            lexemes: elsa::sync::FrozenMap::new(),
            morphology: Morphology::default(),
            lookups: Lookups::default(),
            lang: String::new(),
            stop_words: HashSet::new(),
        }
    }
}

/// Port of `spacy.tokens.Lexeme` (the `LexemeC` struct). `rank`/`cluster`
/// come from the vectors/cluster tables which en_core_web_sm does not ship,
/// so they are always OOV_RANK/0 at inference.
#[derive(Debug, Default, Clone)]
pub struct Lexeme {
    pub orth: HashT,
    pub lower: HashT,
    pub norm: HashT,
    pub shape: HashT,
    pub prefix: HashT,
    pub suffix: HashT,
    pub cluster: u64,
    pub lang: u64,
    /// Character length of the word (`LexemeC.length`, `len(string)`).
    pub length: u16,
    /// Vector rank (`LexemeC.id`), OOV_RANK when the vocab has no vectors.
    pub rank: u64,
    pub flags: LexFlags,
}

impl Lexeme {
    /// Port of `lexeme.EMPTY_LEXEME`: zeroed except `id = OOV_RANK`.
    pub fn empty() -> Self {
        Lexeme {
            rank: OOV_RANK,
            ..Default::default()
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct LexFlags {
    pub is_alpha: bool,
    pub is_ascii: bool,
    pub is_digit: bool,
    pub is_lower: bool,
    pub is_punct: bool,
    pub is_space: bool,
    pub is_title: bool,
    pub is_upper: bool,
    pub like_url: bool,
    pub like_num: bool,
    pub like_email: bool,
    pub is_stop: bool,
    pub is_oov: bool,
    pub is_bracket: bool,
    pub is_quote: bool,
    pub is_left_punct: bool,
    pub is_right_punct: bool,
    pub is_currency: bool,
}

/// Port of the attribute getters loop in `Vocab._new_lexeme`: every getter in
/// `lex_attr_getters` is applied to the string; string values are interned
/// (in getter order — lower, norm, prefix, suffix, shape, lang — matching the
/// LEX_ATTRS dict order) and flag getters (attr < 64) set bits.
pub fn derive_lexeme(vocab: &Vocab, s: &str, orth: HashT) -> Lexeme {
    // vocab.pyx: `if string == "": return &EMPTY_LEXEME`
    if s.is_empty() {
        return Lexeme::empty();
    }
    let mut flags = LexFlags::default();

    // attrs.LOWER: `string.lower()`
    let lower = lex_attrs::lower(s);
    let lower_h = vocab.strings.add(&lower);

    // attrs.NORM: add_lookups(LEX_ATTRS[NORM] = lower, BASE_NORMS), wrapped
    // with the `lexeme_norm` lookups table when present (lookups setter).
    let norm = norm_getter(vocab, s);
    let norm_h = vocab.strings.add(&norm);

    // attrs.PREFIX / attrs.SUFFIX
    let prefix = lex_attrs::prefix(s);
    let prefix_h = vocab.strings.add(prefix);
    let suffix = lex_attrs::suffix(s);
    let suffix_h = vocab.strings.add(suffix);

    // Flag getters (attr < 64 → flags bitfield):
    // IS_ALPHA, IS_DIGIT, IS_LOWER, IS_SPACE, IS_TITLE, IS_UPPER,
    // IS_STOP (partial with model stop words), LIKE_EMAIL, LIKE_NUM,
    // IS_PUNCT, IS_ASCII.
    flags.is_alpha = lex_attrs::is_alpha(s);
    flags.is_digit = lex_attrs::is_digit(s);
    flags.is_lower = lex_attrs::is_lower(s);
    flags.is_space = lex_attrs::is_space(s);
    flags.is_title = lex_attrs::is_title(s);
    flags.is_upper = lex_attrs::is_upper(s);
    flags.is_stop = vocab.stop_words.contains(lower.as_str()); // is_stop(string) = string.lower() in stops
    flags.like_email = lex_attrs::like_email(s);
    flags.like_num = lex_attrs::like_num(s);
    flags.is_punct = lex_attrs::is_punct(s);
    flags.is_ascii = lex_attrs::is_ascii(s);

    // attrs.SHAPE: word_shape
    let shape = lex_attrs::word_shape(s);
    let shape_h = vocab.strings.add(&shape);

    // IS_BRACKET, IS_QUOTE, IS_LEFT_PUNCT, IS_RIGHT_PUNCT, IS_CURRENCY,
    // LIKE_URL.
    flags.is_bracket = lex_attrs::is_bracket(s);
    flags.is_quote = lex_attrs::is_quote(s);
    flags.is_left_punct = lex_attrs::is_left_punct(s);
    flags.is_right_punct = lex_attrs::is_right_punct(s);
    flags.is_currency = lex_attrs::is_currency(s);
    flags.like_url = lex_attrs::like_url(s);

    // attrs.LANG (partial `get_lang`): the vocab's language code.
    let lang_h = vocab.strings.add(&vocab.lang);

    // `lex.length = len(string)` (Python character length).
    let length = s.chars().count() as u16;

    Lexeme {
        orth,
        lower: lower_h,
        norm: norm_h,
        shape: shape_h,
        prefix: prefix_h,
        suffix: suffix_h,
        // No brown-cluster table in the model → 0 (`lexeme_cluster` lookup
        // default). No vectors → `lex.id = OOV_RANK` (set below).
        cluster: 0,
        lang: lang_h,
        length,
        rank: OOV_RANK,
        flags,
    }
}

/// Port of the NORM getter chain: `add_lookups(add_lookups(lower,
/// BASE_NORMS), lookups["lexeme_norm"])`. `Table.__contains__` hashes string
/// keys with `get_string_id`, so the lexeme_norm table is queried by the
/// hash of the original string; BASE_NORMS is a plain dict queried by
/// string; the default is `string.lower()`.
fn norm_getter(vocab: &Vocab, s: &str) -> String {
    if let Some(table) = vocab.lookups.get_table("lexeme_norm") {
        if let Some(v) = table.get(&get_string_id(s)) {
            return v.clone();
        }
    }
    if let Some((_, v)) = BASE_NORMS.iter().find(|(k, _)| *k == s) {
        return v.to_string();
    }
    s.to_lowercase()
}

/// Helper used by tests/builders: is `s` a stop word for this vocab.
pub fn is_stop(vocab: &Vocab, s: &str) -> bool {
    vocab.stop_words.contains(&s.to_lowercase())
}
