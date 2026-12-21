//! spaCy StringStore + exact string hashing.
//! Port of `spacy/strings.pyx` and the murmurhash dependency, spaCy v3.8.21
//! (tag release-v3.8.21, murmurhash 1.0.16). Hashing MUST be byte-for-byte
//! compatible with the Python implementation or no pretrained model will load.
//!
//! Hash: MurmurHash64A (Austin Appleby), seed 1, over the UTF-8 bytes of the
//! string, result used raw (u64) — spaCy has no post-hash normalization
//! (`_normalize_hash` does not exist anywhere in spaCy/murmurhash).
//!
//! Reserved symbols: strings equal to a name in `spacy/symbols.pyx` IDS (457
//! entries, IDs 0..456) hash to their fixed symbol ID, not to murmurhash. The
//! empty string always maps to 0 without being interned.

mod symbols;

pub use symbols::SYMBOL_NAMES;
pub use symbols::symbol_id;

pub type HashT = u64;

const MURMUR_M: u64 = 0xc6a4a7935bd1e995;
const MURMUR_R: u32 = 47;
const MURMUR_SEED: u64 = 1;

/// The exact hash spaCy uses for strings: MurmurHash64A over UTF-8 bytes,
/// seed 1, no normalization. Port of `spacy.strings.hash_string` /
/// `hash_utf8` (`murmurhash.mrmr.hash64` → `MurmurHash64A`).
///
/// Takes bytes (the UTF-8 encoding) so callers can hash raw byte strings like
/// the Python `bytes` path in `StringStore.add`.
pub fn hash_string(s: &[u8]) -> HashT {
    murmurhash64a(s, MURMUR_SEED)
}

/// MurmurHash64A (Austin Appleby), the exact variant shipped in the
/// `murmurhash` package (`murmurhash/MurmurHash2.h`). The 64-bit block loads
/// in the C reference are little-endian (`getblock`), reproduced here with
/// `u64::from_le_bytes` so the result is platform-independent and matches
/// x86-64/aarch64 builds of the Python package.
pub fn murmurhash64a(data: &[u8], seed: u64) -> HashT {
    let len = data.len();
    let mut h = seed ^ ((len as u64).wrapping_mul(MURMUR_M));

    let nblocks = len / 8;
    for i in 0..nblocks {
        let mut k = u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
        k = k.wrapping_mul(MURMUR_M);
        k ^= k >> MURMUR_R;
        k = k.wrapping_mul(MURMUR_M);
        h ^= k;
        h = h.wrapping_mul(MURMUR_M);
    }

    // Tail: the C switch fallthrough XORs each remaining byte into its
    // little-endian byte position (p[0] << 0, p[1] << 8, ...) then multiplies
    // once.
    let tail = &data[nblocks * 8..];
    for (i, &b) in tail.iter().enumerate() {
        h ^= (b as u64) << (8 * i);
    }
    if !tail.is_empty() {
        h = h.wrapping_mul(MURMUR_M);
    }

    // Final avalanche.
    h ^= h >> MURMUR_R;
    h = h.wrapping_mul(MURMUR_M);
    h ^= h >> MURMUR_R;
    h
}

/// Port of `spacy.strings.get_string_id` for string inputs: empty string → 0,
/// reserved symbol name → its fixed ID, otherwise the murmurhash (without
/// interning).
pub fn get_string_id(s: &str) -> HashT {
    if s.is_empty() {
        return 0;
    }
    if let Some(id) = symbol_id(s) {
        return id;
    }
    hash_string(s.as_bytes())
}

/// Bidirectional store of interned strings, keyed by their hash.
/// Port of `spacy.strings.StringStore`.
///
/// Interning happens on shared (immutable) `Vocab` references during doc
/// construction, so the store uses interior mutability. Append-only, exactly
/// like the Python store at inference time (ids only matter for
/// serialization order).
///
/// Reserved-symbol semantics (ported from strings.pyx): `add("NOUN")` returns
/// the symbol ID 92 without interning; `get(0)` is `""`; any id `< 457`
/// resolves to its symbol name even when never interned.
#[derive(Debug, Default)]
pub struct StringStore {
    hash_to_str: elsa::sync::FrozenMap<HashT, Box<str>>,
    str_to_hash: std::sync::Mutex<std::collections::HashMap<String, HashT>>,
    /// Interned strings in insertion order; mirrors `StringStore.__iter__`
    /// (`keys` + `_transient_keys` in the Cython store).
    ordered: std::sync::Mutex<Vec<HashT>>,
}

impl StringStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern `s`; returns its spaCy hash.
    /// Port of `StringStore.add` (str path).
    pub fn add(&self, s: &str) -> HashT {
        if s.is_empty() {
            return 0;
        }
        if let Some(id) = symbol_id(s) {
            // Reserved symbols are returned verbatim and never interned,
            // exactly like strings.pyx (`if string in SYMBOLS_BY_STR: return
            // SYMBOLS_BY_STR[string]`).
            return id;
        }
        if let Some(&h) = self.str_to_hash.lock().unwrap().get(s) {
            return h;
        }
        let h = hash_string(s.as_bytes());
        self.hash_to_str.insert(h, s.into());
        self.str_to_hash.lock().unwrap().insert(s.to_string(), h);
        self.ordered.lock().unwrap().push(h);
        h
    }

    /// Look up a string by its hash.
    /// Port of `StringStore.__getitem__` (int path): 0 → `""`, ids below the
    /// symbol table resolve to symbol names, anything else must be interned.
    pub fn get(&self, hash: HashT) -> Option<&str> {
        if hash == 0 {
            return Some("");
        }
        let idx = hash as usize;
        if idx < SYMBOL_NAMES.len() {
            return Some(SYMBOL_NAMES[idx]);
        }
        self.hash_to_str.get(&hash)
    }

    /// Port of `StringStore.__getitem__` for string inputs: always resolves —
    /// empty → 0, reserved symbol → its ID, otherwise the murmurhash — even
    /// when the string was never interned (Python's `store["mango"]` is a
    /// pure hash, it does not consult the intern map). To test membership
    /// use `contains`.
    pub fn find(&self, s: &str) -> Option<HashT> {
        Some(get_string_id(s))
    }

    /// Port of `StringStore.__contains__` (str path).
    pub fn contains(&self, s: &str) -> bool {
        if s.is_empty() {
            return true;
        }
        if symbol_id(s).is_some() {
            return true;
        }
        let h = hash_string(s.as_bytes());
        if (h as usize) < SYMBOL_NAMES.len() {
            return true;
        }
        self.hash_to_str.get(&h).is_some()
    }

    pub fn len(&self) -> usize {
        self.ordered.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Interned strings in insertion order, paired with their hashes.
    /// Port of `StringStore.__iter__` (non-transient keys only; the
    /// inference-only Rust port has no memory-zone transient pool).
    pub fn iter<'a>(&'a self) -> impl Iterator<Item = (HashT, &'a str)> + 'a {
        let store = &self.hash_to_str;
        let hs = self.ordered.lock().unwrap().clone();
        hs.into_iter().map(move |h| {
            let s = store.get(&h).unwrap_or_else(|| {
                // Reserved ids are never interned; iter only yields interned
                // keys, so this is unreachable in practice.
                SYMBOL_NAMES
                    .get(h as usize)
                    .copied()
                    .unwrap_or("<corrupt store>")
            });
            (h, s)
        })
    }

    /// Parse `vocab/strings.json`: a JSON array of strings, in file order
    /// (which spaCy writes sorted). Port of `StringStore.from_disk`.
    pub fn from_strings_json(bytes: &[u8]) -> serde_json::Result<Self> {
        let strings: Vec<String> = serde_json::from_slice(bytes)?;
        let store = Self::new();
        for s in strings {
            store.add(&s);
        }
        Ok(store)
    }

    /// Serialize as the `vocab/strings.json` JSON array: sorted
    /// lexicographically, matching `StringStore.to_disk`/`to_bytes`
    /// (`sorted(self)`; Python's sort is by code point and Rust's `String`
    /// ordering is byte-wise UTF-8, which is code-point order).
    pub fn to_strings_json(&self) -> String {
        let mut strings: Vec<&str> = self
            .ordered
            .lock()
            .unwrap()
            .iter()
            .map(|&h| self.hash_to_str.get(&h).unwrap())
            .collect();
        strings.sort_unstable();
        serde_json::to_string(&strings).expect("strings.json serialization")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn murmur64a_known_vectors() {
        // Ground truth from spacy 3.8.21 + murmurhash 1.0.16
        // (`spacy.strings.hash_string`).
        assert_eq!(hash_string(b"hello"), 5983625672228268878);
        assert_eq!(hash_string(b"Hello"), 15777305708150031551);
        assert_eq!(hash_string(b"!"), 17494803046312582752);
        assert_eq!(hash_string(b"Number=Sing|Person=3"), 10599466845694258921);
        assert_eq!(hash_string(b""), 14313749767032693980);
        assert_eq!(hash_string(b"NOUN"), 1979547925953114071);
    }

    #[test]
    fn store_reserved_symbols() {
        let s = StringStore::new();
        assert_eq!(s.add(""), 0);
        assert_eq!(s.add("NOUN"), 92);
        assert_eq!(s.add("IS_ALPHA"), 1);
        assert_eq!(s.add("VERB"), 100);
        assert_eq!(s.add("_"), 456);
        // Non-symbol words hash normally.
        assert_eq!(s.add("apple"), hash_string(b"apple"));
        // Symbols are not interned; non-symbols are.
        assert_eq!(s.len(), 1);
        assert_eq!(s.get(0), Some(""));
        assert_eq!(s.get(92), Some("NOUN"));
        assert_eq!(s.get(456), Some("_"));
        assert_eq!(s.get(1), Some("IS_ALPHA"));
        assert!(s.contains("NOUN"));
        assert_eq!(s.find("NOUN"), Some(92));
    }

    #[test]
    fn store_roundtrip_sorted() {
        let s = StringStore::new();
        s.add("zebra");
        s.add("apple");
        s.add("mango");
        let json = s.to_strings_json();
        assert_eq!(json, r#"["apple","mango","zebra"]"#);
        let s2 = StringStore::from_strings_json(json.as_bytes()).unwrap();
        assert_eq!(s2.len(), 3);
        assert_eq!(s2.find("apple"), s.find("apple"));
        // loading re-sets the store: iteration follows the file order
        // (Python `_reset_and_load`), i.e. sorted here.
        let order: Vec<&str> = s2.iter().map(|(_, s)| s).collect();
        assert_eq!(order, ["apple", "mango", "zebra"]);
        // while the freshly-built store keeps insertion order
        let order: Vec<&str> = s.iter().map(|(_, s)| s).collect();
        assert_eq!(order, ["zebra", "apple", "mango"]);
    }
}
