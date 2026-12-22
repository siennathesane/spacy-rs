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
    /// `Vocab.vectors` (vocab.pyx): None until a vectors table is loaded
    /// (`vocab.vectors = Vectors(...)` / `Vocab.from_disk`). en_core_web_sm
    /// ships an empty table; md/lg load 20k-row tables here.
    pub vectors: Option<Arc<spacy_vectors::Vectors>>,
    /// `Vocab.get_noun_chunks` (vocab.pyx): the language's `noun_chunks`
    /// syntax iterator used by `Doc.noun_chunks`; None → E894. Set via
    /// `syntax_iterators::wire_noun_chunks` (defaults.syntax_iterators
    /// wiring).
    pub get_noun_chunks:
        Option<fn(&crate::doc::Doc) -> crate::Result<Vec<(usize, usize, HashT)>>>,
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

    /// Replace the vectors table (`vocab.vectors = vectors` / the from_disk
    /// wiring). NOTE the Python setter also merges `vectors.strings` into the
    /// StringStore, and `Vocab.from_disk` clears the lexeme cache afterwards
    /// (`self.length = 0; self._by_orth = PreshMap()`) so lexemes re-derive
    /// with `lex.id` from the loaded table. Our lexeme cache is append-only,
    /// so callers must load vectors BEFORE any lexeme derivation (the package
    /// loader does: strings.json -> vectors -> process).
    pub fn set_vectors(&mut self, vectors: Option<Arc<spacy_vectors::Vectors>>) {
        self.vectors = vectors;
    }

    /// Port of `Vocab.vectors_length` (vocab.pyx): the table's column count
    /// (`vectors.shape[1]`); 0 when no vectors are loaded.
    pub fn vectors_length(&self) -> usize {
        self.vectors.as_ref().map_or(0, |v| v.n_cols())
    }

    /// Port of `Vocab.has_vector(orth)` (vocab.pyx): looks up the lexeme,
    /// takes its `vectors.attr` value (always ORTH for the default-mode
    /// tables we port, i.e. the orth hash itself) and checks
    /// `key in vectors`.
    pub fn has_vector(&self, orth: HashT) -> bool {
        match &self.vectors {
            Some(v) => v.contains(orth),
            None => false,
        }
    }

    /// Port of `Vocab.get_vector(orth)` (vocab.pyx): the table row for the
    /// orth hash when the key has a vector, else a zero vector of the table's
    /// width (`xp.zeros((self.vectors_length,), dtype="f")`).
    pub fn get_vector(&self, orth: HashT) -> Vec<f32> {
        match &self.vectors {
            Some(v) if v.contains(orth) => {
                v.getitem(orth).unwrap_or_default()
            }
            _ => vec![0.0; self.vectors_length()],
        }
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
            vectors: None,
            get_noun_chunks: None,
        }
    }
}

/// Port of `spacy.tokens.Lexeme` (the `LexemeC` struct). `rank` comes from
/// the vectors table (`lex.id = vectors.key2row.get(orth, OOV_RANK)`, set at
/// lexeme derivation — a lexeme derived before vectors load keeps OOV_RANK,
/// matching Python); `cluster` has no cluster table at inference → 0.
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

    /// Port of `Lexeme.vector` (lexeme.pyx): `vocab.get_vector(self.orth)`.
    /// Python raises E010 when `vectors_length == 0`; here an empty table
    /// yields an empty vector (callers that need the error check the width).
    pub fn vector(&self, vocab: &Vocab) -> Vec<f32> {
        vocab.get_vector(self.orth)
    }

    /// Port of `Lexeme.has_vector` (lexeme.pyx): `vocab.has_vector(orth)`.
    pub fn has_vector(&self, vocab: &Vocab) -> bool {
        vocab.has_vector(self.orth)
    }

    /// Port of `Lexeme.vector_norm` (lexeme.pyx):
    /// `numpy.sqrt((vector**2).sum())` — f32 accumulation, f32 sqrt.
    pub fn vector_norm(&self, vocab: &Vocab) -> f64 {
        let vector = self.vector(vocab);
        norm_f32(&vector)
    }
}

/// f32-accumulated L2 norm (`(vector**2).sum()` then `xp.sqrt` on a float32
/// array), returned as f64. Sequential accumulation stands in for numpy's
/// pairwise `.sum()` (last-ulp differences, ~1e-7 relative).
pub(crate) fn norm_f32(vector: &[f32]) -> f64 {
    let total: f32 = vector.iter().map(|v| v * v).sum();
    if total == 0.0 {
        0.0
    } else {
        f64::from(f32::sqrt(total))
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
        // default).
        cluster: 0,
        lang: lang_h,
        length,
        // vocab.pyx `_new_lexeme`:
        //   `lex.id = self.vectors.key2row.get(lex.orth, OOV_RANK)`
        // (or OOV_RANK directly when the vocab has no vectors table).
        rank: vocab
            .vectors
            .as_ref()
            .and_then(|v| v.row_for_key(orth))
            .unwrap_or(OOV_RANK),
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
