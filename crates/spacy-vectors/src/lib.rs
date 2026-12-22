//! Port of `spacy/vectors.pyx` — the `Vectors` container, spaCy v3.8.21
//! (vendored at vendor/spaCy, commit cb8edd439), default and floret mode.
//!
//! Inference surface:
//! - `data` table (`Floats2d`, `<f4`, C-order), `key2row` (hash -> row,
//!   insertion-ordered like the Python dict), `name`.
//! - from_disk/to_disk byte formats (`vectors` npy, `keys` npy (v2 legacy,
//!   read-only), `key2row` msgpack, `vectors.cfg` JSON, `strings.json`
//!   when "strings" is not excluded) — see `to_disk`.
//! - `add`, `__getitem__`, `find`, `get_batch`, `most_similar` with the
//!   exact vectors.pyx algorithm (brute-force cosine over the filled rows,
//!   batched queries, argpartition selection, 4-decimal rounding).
//! - floret mode (`Vectors.mode == "floret"`): fastText-style hashed
//!   bucket tables — `getitem`/`get_batch` compose the vector from the
//!   key's char-ngram bucket rows (see `floret`); `find`/`most_similar`
//!   raise E858, `contains`/`is_full` are always true, `add` is a no-op.
//!   Keys resolve through the StringStore (`vectors.strings`): load the
//!   vocab's `strings.json` into the table (from_disk does it when
//!   "strings" is not excluded, mirroring `Vectors.strings.from_disk`)
//!   or share the Vocab's store before wrapping in `Arc` — Python's
//!   `Vocab.vectors` setter aliases the same store
//!   (`self._vectors.strings = self.strings`).
//!
//! Not ported (inference-irrelevant): `resize`, `prune_vectors`,
//! `deduplicate`, `to_bytes`/`from_bytes` (the model packages load vectors
//! from a vocab directory, not from the Vocab binary blob), `clear`
//! (E859 under floret), `__setitem__` (W115 no-op under floret).

pub mod floret;
pub mod msgpack;

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use ndarray::Array2;
use ndarray_npy::ReadNpyExt;
use spacy_strings::StringStore;

/// `Vectors.mode` (`spacy.vectors.Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Default,
    Floret,
}

impl Mode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Mode::Default => "default",
            Mode::Floret => "floret",
        }
    }
}

/// Global attr id of ORTH (`spacy.attrs.IDS["ORTH"]` = 65): the default
/// `Vectors.attr` value — the key source
/// (`Lexeme.get_struct_attr(lex, vectors.attr)`).
pub const ORTH_ATTR: u64 = 65;

/// Flat error type for the vectors container. Hand-rolled on purpose: no
/// anyhow/thiserror, no nested error trees.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Npy(String),
    Msgpack(String),
    Json(String),
    /// spaCy E058: key not found in the vectors table.
    KeyError(u64),
    /// spaCy E060: table full, cannot add more rows.
    TableFull { rows: usize, cols: usize },
    /// spaCy E197: row out of range for the table.
    RowOutOfRange { row: u64, key: u64 },
    /// spaCy E198: not enough filled rows for the requested n.
    TooFewRows { n: usize, n_rows: usize },
    /// spaCy E858: operation unsupported for this vectors mode
    /// (`Vectors.find`/`most_similar` on floret tables).
    ModeUnsupported {
        mode: &'static str,
        alternative: &'static str,
    },
    /// spaCy E018: a hash could not be resolved to its string via the
    /// vectors' StringStore (floret `get_batch` resolves every key hash).
    StringNotFound(u64),
    /// spaCy E202 (and the `Mode(...)` ValueError): unknown vectors mode
    /// in `vectors.cfg`.
    InvalidMode(String),
    /// spaCy E861/E862/E863/E864: invalid floret vector initialization
    /// (`Vectors.__init__` mode=floret validations).
    FloretInit(String),
    /// spaCy E859: the floret vector table cannot be modified (`clear`).
    FloretImmutable,
    /// Other unsupported operations.
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Npy(e) => write!(f, "npy error: {e}"),
            Error::Msgpack(e) => write!(f, "msgpack error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
            Error::KeyError(key) => {
                write!(f, "E058: Can't find key {key} in the vectors table")
            }
            Error::TableFull { rows, cols } => write!(
                f,
                "E060: Can't add more vectors, table is full ({rows} rows x {cols} cols)"
            ),
            Error::RowOutOfRange { row, key } => {
                write!(f, "E197: the row {row} is out of bounds for the key {key}")
            }
            Error::TooFewRows { n, n_rows } => write!(
                f,
                "E198: Can't ask for the {n} most similar vectors, table only has {n_rows} filled"
            ),
            Error::ModeUnsupported { mode, alternative } => write!(
                f,
                "E858: The {mode} vector table does not support this operation. {alternative}"
            ),
            Error::StringNotFound(hash) => write!(
                f,
                "E018: Can't retrieve string for hash '{hash}'. This usually refers to an issue with the `Vocab` or `StringStore`."
            ),
            Error::InvalidMode(mode) => write!(
                f,
                "E202: Unsupported vectors mode '{mode}'. Supported modes: ['default', 'floret']."
            ),
            Error::FloretInit(msg) => write!(f, "{msg}"),
            Error::FloretImmutable => {
                write!(f, "E859: The floret vector table cannot be modified.")
            }
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// `most_similar` result triple: `(keys, best_rows, scores)` (vectors.pyx).
#[derive(Debug, Clone, PartialEq)]
pub struct MostSimilar {
    /// Key hashes pointing at the best rows (last key wins per row, like the
    /// Python `row2key` dict comprehension).
    pub keys: Array2<u64>,
    /// Row indices into `data` (real rows, mapped back through `filled`).
    pub best_rows: Array2<i64>,
    /// Cosine scores, rounded to 4 decimals and clipped to [-1, 1].
    pub scores: Array2<f32>,
}

/// Port of `spacy.vectors.Vectors` (modes "default" and "floret"). The
/// vectors table maps arbitrary uint64 keys (string hashes) onto rows of an
/// `(rows, dims)` float32 matrix; multiple keys may share a row and not
/// every row needs to be assigned (default mode). In floret mode there is
/// no key2row mapping — vectors are composed from the key's char-ngram
/// bucket rows via MurmurHash3_x64_128 (see `floret`).
///
/// `key2row` is kept as an insertion-ordered vector of pairs plus a lookup
/// index — Python dicts preserve insertion order and `most_similar`/`find`
/// row2key semantics (`{row: key for key, row in self.key2row.items()}`) are
/// order-dependent (the last key inserted for a row wins).
///
/// `strings` mirrors `Vectors.strings` (the StringStore keys resolve
/// against; Python aliases the Vocab's store in the `Vocab.vectors`
/// setter). It is populated by `from_disk` when "strings" is not excluded
/// (from `strings.json` next to the table) or set by the caller sharing
/// the Vocab's store.
#[derive(Debug, Clone)]
pub struct Vectors {
    /// `(n_rows, n_cols)` table, C-order float32.
    pub data: Array2<f32>,
    pub name: Option<String>,
    /// `Vectors.mode` ("default" | "floret").
    pub mode: Mode,
    /// Floret settings (`vectors.cfg` / `__init__` defaults; inert in
    /// default mode).
    pub minn: u32,
    pub maxn: u32,
    pub hash_count: u32,
    pub hash_seed: u32,
    pub bow: String,
    pub eow: String,
    /// The token attribute keys are taken from (global attr id, ORTH = 65).
    pub attr: u64,
    /// `Vectors.strings`: the store key hashes resolve to strings in
    /// (floret lookups need it). `None` = not loaded (every non-empty
    /// lookup then fails like an empty Python store, E018).
    pub strings: Option<Arc<StringStore>>,
    /// Insertion-ordered `(key, row)` pairs (`key2row` dict; empty in
    /// floret mode).
    key2row: Vec<(u64, u64)>,
    /// `key -> position in key2row`.
    key_index: HashMap<u64, usize>,
    /// Rows not yet assigned to any key (`cppset<int> _unset`, an ordered
    /// set — `add` picks `deref(self._unset.begin())`, i.e. the smallest).
    unset: BTreeSet<u64>,
}

impl Vectors {
    /// `Vectors(shape=(rows, cols))`: zeroed table, every row unset.
    pub fn new(shape: (usize, usize)) -> Self {
        let data = Array2::zeros(shape);
        let unset = (0..shape.0 as u64).collect();
        Vectors {
            data,
            name: None,
            mode: Mode::Default,
            minn: 0,
            maxn: 0,
            hash_count: 1,
            hash_seed: 0,
            bow: "<".to_string(),
            eow: ">".to_string(),
            attr: ORTH_ATTR,
            strings: Some(Arc::new(StringStore::new())),
            key2row: Vec::new(),
            key_index: HashMap::new(),
            unset,
        }
    }

    /// `Vectors(data=..., keys=...)`: table built from data (all rows
    /// considered assigned — vectors.pyx sets `_unset = cppset()`), with
    /// optional row-aligned keys (`self.add(key, row=i)` for each).
    pub fn from_data(data: Array2<f32>, keys: Option<&[u64]>, name: Option<&str>) -> Result<Self> {
        let mut v = Vectors {
            data,
            name: name.map(str::to_owned),
            mode: Mode::Default,
            minn: 0,
            maxn: 0,
            hash_count: 1,
            hash_seed: 0,
            bow: "<".to_string(),
            eow: ">".to_string(),
            attr: ORTH_ATTR,
            strings: Some(Arc::new(StringStore::new())),
            key2row: Vec::new(),
            key_index: HashMap::new(),
            unset: BTreeSet::new(),
        };
        if let Some(keys) = keys {
            for (i, key) in keys.iter().enumerate() {
                v.add(*key, None, Some(i as u64))?;
            }
        }
        Ok(v)
    }

    /// `Vectors(mode="floret", data=..., minn=..., maxn=..., hash_count=...,
    /// hash_seed=..., bow=..., eow=..., attr=...)` with the exact
    /// `__init__` validations (vectors.pyx):
    /// - E863: `maxn` must be >= `minn`;
    /// - E862: `hash_count` must be 1-4;
    /// - E864: `data` is required (passed here as a parameter);
    /// - E861: no `keys` (no keys parameter at all).
    /// All rows count as assigned (`_unset = cppset()`).
    #[allow(clippy::too_many_arguments)]
    pub fn floret(
        data: Array2<f32>,
        minn: u32,
        maxn: u32,
        hash_count: u32,
        hash_seed: u32,
        bow: &str,
        eow: &str,
        attr: u64,
    ) -> Result<Self> {
        if maxn < minn {
            return Err(Error::FloretInit(
                "E863: 'maxn' must be greater than or equal to 'minn'.".into(),
            ));
        }
        if !(1..5).contains(&hash_count) {
            return Err(Error::FloretInit(
                "E862: 'hash_count' must be between 1-4 for floret vectors.".into(),
            ));
        }
        Ok(Vectors {
            data,
            name: None,
            mode: Mode::Floret,
            minn,
            maxn,
            hash_count,
            hash_seed,
            bow: bow.to_string(),
            eow: eow.to_string(),
            attr,
            strings: Some(Arc::new(StringStore::new())),
            key2row: Vec::new(),
            key_index: HashMap::new(),
            unset: BTreeSet::new(),
        })
    }

    /// `Vectors.shape` — `(rows, dims)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.data.nrows(), self.data.ncols())
    }

    /// `Vectors.size` — `rows * dims`.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// `Vectors.__len__` — number of rows in the table.
    pub fn n_rows(&self) -> usize {
        self.data.nrows()
    }

    /// Vector width (`Vocab.vectors_length`).
    pub fn n_cols(&self) -> usize {
        self.data.ncols()
    }

    /// `Vectors.n_keys` — number of keys (not unique vectors). NOTE the
    /// raw count: Python returns -1 for floret tables (see
    /// `n_keys_reported`); here that sentinel has no usize value, floret
    /// tables have an empty key2row and report 0.
    pub fn n_keys(&self) -> usize {
        self.key2row.len()
    }

    /// `Vectors.n_keys` with the exact Python return convention: -1 for
    /// floret tables (the key count is meaningless — vectors are hashed,
    /// not keyed).
    pub fn n_keys_reported(&self) -> i64 {
        match self.mode {
            Mode::Floret => -1,
            Mode::Default => self.key2row.len() as i64,
        }
    }

    /// `Vectors.is_full` — no unassigned rows left; always true in floret
    /// mode (nothing can be added).
    pub fn is_full(&self) -> bool {
        if self.mode == Mode::Floret {
            return true;
        }
        self.unset.is_empty()
    }

    /// `Vectors.__contains__` — whether the key has a row; always true in
    /// floret mode (any key composes from ngram buckets — this is what
    /// makes `Vocab.has_vector` true for every word under floret).
    pub fn contains(&self, key: u64) -> bool {
        if self.mode == Mode::Floret {
            return true;
        }
        self.key_index.contains_key(&key)
    }

    /// Iterate `(key, row)` in insertion order (`Vectors.__iter__`/`items`).
    pub fn key2row(&self) -> &[(u64, u64)] {
        &self.key2row
    }

    /// `key2row.get(key)` — the row for a key, if mapped.
    pub fn row_for_key(&self, key: u64) -> Option<u64> {
        self.key_index.get(&key).map(|&i| self.key2row[i].1)
    }

    /// `find(row=...)`: the key pointing at a row (LAST key wins, matching
    /// `{row: key for key, row in self.key2row.items()}`).
    pub fn key_for_row(&self, row: u64) -> Option<u64> {
        let mut found = None;
        for &(key, r) in &self.key2row {
            if r == row {
                found = Some(key);
            }
        }
        found
    }

    /// `Vectors.add(key, vector=..., row=...)` (vectors.pyx): map a key to
    /// an existing row or claim the smallest unassigned row. Erases the row
    /// from `_unset`; `vector` overwrites `data[row]`.
    ///
    /// Floret mode (Python: W115 warning, returns -1): a no-op — the
    /// result carries the -1 sentinel as `u64::MAX` (no row was added;
    /// Python's `Vocab.set_vector` checks `row >= 0` and skips).
    pub fn add(
        &mut self,
        key: u64,
        vector: Option<&[f32]>,
        row: Option<u64>,
    ) -> Result<u64> {
        if self.mode == Mode::Floret {
            return Ok(u64::MAX); // Python -1
        }
        let row = match row {
            Some(row) => row,
            None => {
                if let Some(&pos) = self.key_index.get(&key) {
                    self.key2row[pos].1
                } else if let Some(&first) = self.unset.iter().next() {
                    // deref(self._unset.begin()) — smallest unset row.
                    first
                } else {
                    let (rows, cols) = self.shape();
                    return Err(Error::TableFull { rows, cols });
                }
            }
        };
        if row as usize >= self.data.nrows() {
            return Err(Error::RowOutOfRange { row, key });
        }
        // Python dict semantics: re-adding a key keeps its insertion slot.
        match self.key_index.get(&key) {
            Some(&pos) => self.key2row[pos].1 = row,
            None => {
                self.key_index.insert(key, self.key2row.len());
                self.key2row.push((key, row));
            }
        }
        if let Some(vec) = vector {
            if vec.len() != self.data.ncols() {
                return Err(Error::Unsupported(format!(
                    "vector length {} does not match table width {}",
                    vec.len(),
                    self.data.ncols()
                )));
            }
            let mut r = self.data.row_mut(row as usize);
            for (c, v) in vec.iter().enumerate() {
                r[c] = *v;
            }
        }
        self.unset.remove(&row);
        Ok(row)
    }

    /// `Vectors[key]` (`__getitem__`): vector for an existing key, KeyError
    /// (E058) otherwise. Floret mode composes the vector from the key's
    /// ngram buckets (`get_batch([key])[0]`; the key hash must resolve to
    /// its string via the StringStore, E018 otherwise).
    pub fn getitem(&self, key: u64) -> Result<Vec<f32>> {
        match self.mode {
            Mode::Default => match self.row_for_key(key) {
                Some(row) => Ok(self.data.row(row as usize).to_vec()),
                None => Err(Error::KeyError(key)),
            },
            Mode::Floret => {
                let batch = self.get_batch(&[key])?;
                Ok(batch.row(0).to_vec())
            }
        }
    }

    /// `find(key=...)`: the row for a key, or -1 when missing.
    ///
    /// NOTE the frozen spacy-nn seam consumes `find_keys` with an
    /// infallible signature, so floret tables return -1 here instead of
    /// the Python E858 ValueError (`Vectors.find` raises for floret).
    /// Callers that must match Python exactly (or want the loud error)
    /// use `find_key_checked` / `find_keys_checked` — and like spaCy's
    /// `spacy/ml/staticvectors.py`, a floret table must take the
    /// `get_batch` path, never the find path.
    pub fn find_key(&self, key: u64) -> i64 {
        match self.mode {
            Mode::Floret => -1,
            Mode::Default => self.row_for_key(key).map(|r| r as i64).unwrap_or(-1),
        }
    }

    /// `find(keys=...)`: rows for keys (-1 when missing), as int64. See
    /// `find_key` for the floret -1 note.
    pub fn find_keys(&self, keys: &[u64]) -> Vec<i64> {
        keys.iter().map(|&k| self.find_key(k)).collect()
    }

    /// `Vectors.find(key=...)` with the exact Python error semantics:
    /// E858 for floret tables.
    pub fn find_key_checked(&self, key: u64) -> Result<i64> {
        if self.mode == Mode::Floret {
            return Err(Error::ModeUnsupported {
                mode: self.mode.as_str(),
                alternative: "Use Vectors[key] instead.",
            });
        }
        Ok(self.find_key(key))
    }

    /// `Vectors.find(keys=...)` with the exact Python error semantics:
    /// E858 for floret tables.
    pub fn find_keys_checked(&self, keys: &[u64]) -> Result<Vec<i64>> {
        if self.mode == Mode::Floret {
            return Err(Error::ModeUnsupported {
                mode: self.mode.as_str(),
                alternative: "Use Vectors[key] instead.",
            });
        }
        Ok(self.find_keys(keys))
    }

    /// `Vectors.get_batch(keys)`. Default mode: `find(keys=...)` then gather
    /// rows. NOTE the vectors.pyx quirk preserved here: missing keys are -1
    /// and numpy fancy indexing wraps negative indices, so an OOV key reads
    /// the LAST table row; callers that need zero vectors for OOV keys must
    /// mask them (StaticVectors zeroes those rows after its projection).
    ///
    /// Floret mode: compose each key from its ngram bucket rows
    /// (`floret::get_batch_floret`); key hashes resolve through the
    /// StringStore (E018 for unknown hashes; hash 0 -> "" -> zero row).
    pub fn get_batch(&self, keys: &[u64]) -> Result<Array2<f32>> {
        match self.mode {
            Mode::Default => self.get_batch_default(keys),
            Mode::Floret => self.get_batch_floret(keys),
        }
    }

    fn get_batch_default(&self, keys: &[u64]) -> Result<Array2<f32>> {
        if self.data.nrows() == 0 {
            return Err(Error::Unsupported(
                "get_batch on an empty vectors table (numpy would raise IndexError)".into(),
            ));
        }
        let width = self.data.ncols();
        let mut out = Array2::<f32>::zeros((keys.len(), width));
        for (i, &key) in keys.iter().enumerate() {
            // numpy data[rows] wrap-around for -1 -> last row.
            let row = self
                .row_for_key(key)
                .map(|r| r as usize)
                .unwrap_or(self.data.nrows() - 1);
            out.row_mut(i).assign(&self.data.row(row));
        }
        Ok(out)
    }

    fn get_batch_floret(&self, keys: &[u64]) -> Result<Array2<f32>> {
        // keys = [self.strings.as_string(key) for key in keys] — every key
        // must resolve (Python raises KeyError E018 on the first miss,
        // before the all-empty shortcut). An empty batch returns the
        // all-empty zero matrix without touching the store.
        if keys.is_empty() {
            return Ok(Array2::zeros((0, self.data.ncols())));
        }
        // an empty Python store still resolves hash 0 ("") and reserved
        // symbol ids via the symbol table; with no store loaded here only
        // hash 0 resolves (constructors always provide a store, so this
        // branch only triggers if a caller clears `strings`)
        let resolved: Vec<&str> = match self.strings.as_ref() {
            Some(store) => keys
                .iter()
                .map(|&key| store.get(key).ok_or(Error::StringNotFound(key)))
                .collect::<std::result::Result<_, _>>()?,
            None => keys
                .iter()
                .map(|&key| {
                    if key == 0 {
                        Ok("")
                    } else {
                        Err(Error::StringNotFound(key))
                    }
                })
                .collect::<std::result::Result<_, _>>()?,
        };
        floret::get_batch_floret(
            &self.data,
            &resolved,
            &self.bow,
            &self.eow,
            self.minn,
            self.maxn,
            self.hash_seed,
            self.hash_count,
        )
    }

    /// Recompute `_unset` from `key2row` (`_sync_unset`).
    fn sync_unset(&mut self) {
        let filled: BTreeSet<u64> = self.key2row.iter().map(|&(_, row)| row).collect();
        self.unset = (0..self.data.nrows() as u64)
            .filter(|row| !filled.contains(row))
            .collect();
    }

    /// `Vectors.most_similar(queries, batch_size=1024, n=1, sort=True)`
    /// (vectors.pyx), exact algorithm: normalize the filled rows, cosine
    /// against normalized query batches, top-n by `argpartition`, then
    /// sort by descending score, map rows back through `filled`, round
    /// scores to 4 decimals (numpy `around`, half-to-even) and clip.
    ///
    /// Numerics note: numpy selects the top-n via introselect; with `sort`
    /// and distinct scores the final per-query ranking is well-defined. The
    /// f32 dot products differ from numpy's BLAS in the last ulp, so scores
    /// may differ by ~1e-7 before rounding.
    ///
    /// Floret mode raises E858 (vectors.pyx), like `find`.
    pub fn most_similar(
        &self,
        queries: &Array2<f32>,
        batch_size: usize,
        n: usize,
        sort: bool,
    ) -> Result<MostSimilar> {
        if self.mode == Mode::Floret {
            return Err(Error::ModeUnsupported {
                mode: self.mode.as_str(),
                alternative: "",
            });
        }
        let filled: Vec<u64> = {
            // sorted(list({row for row in self.key2row.values()}))
            let mut rows: Vec<u64> = self.key2row.iter().map(|&(_, row)| row).collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        };
        if filled.len() < n {
            return Err(Error::TooFewRows {
                n,
                n_rows: filled.len(),
            });
        }
        // norms = linalg.norm(data[filled], axis=1, keepdims=True); 0 -> 1.
        let vectors = self.normalized_rows(&filled)?;
        let (n_q, n_cols_q) = (queries.nrows(), queries.ncols());
        if n_cols_q != vectors.ncols() {
            return Err(Error::Unsupported(format!(
                "query width {n_cols_q} does not match vector width {}",
                vectors.ncols()
            )));
        }
        let batch_size = batch_size.max(1);
        let mut best_rows = Array2::<i64>::zeros((n_q, n));
        let mut scores = Array2::<f32>::zeros((n_q, n));
        let mut start = 0usize;
        while start < n_q {
            let end = (start + batch_size).min(n_q);
            let batch = queries.slice(ndarray::s![start..end, ..]);
            let sims = cosine_batch(&batch, &vectors); // (b, filled.len())
            for (bi, row_sims) in sims.axis_iter(ndarray::Axis(0)).enumerate() {
                let picked = top_n(row_sims, n);
                for (j, &(idx, score)) in picked.iter().enumerate() {
                    best_rows[[start + bi, j]] = filled[idx] as i64;
                    scores[[start + bi, j]] = score;
                }
            }
            // sort and n >= 2: argsort(scores)[:, ::-1] — descending by score.
            if sort && n >= 2 {
                for bi in start..end {
                    let mut order: Vec<usize> = (0..n).collect();
                    order.sort_by(|&a, &b| {
                        scores[[bi, b]]
                            .partial_cmp(&scores[[bi, a]])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let row_scores: Vec<f32> = order.iter().map(|&j| scores[[bi, j]]).collect();
                    let row_rows: Vec<i64> = order.iter().map(|&j| best_rows[[bi, j]]).collect();
                    for (j, s) in row_scores.iter().enumerate() {
                        scores[[bi, j]] = *s;
                        best_rows[[bi, j]] = row_rows[j];
                    }
                }
            }
            start = end;
        }
        // best_rows = filled[best_rows] (already real rows above), then keys
        // via row2key (last key wins per row).
        let mut keys = Array2::<u64>::zeros((n_q, n));
        for i in 0..n_q {
            for j in 0..n {
                let row = best_rows[[i, j]] as u64;
                keys[[i, j]] = self.key_for_row(row).unwrap_or(0);
            }
        }
        // scores = around(scores, decimals=4); clip(-1, 1).
        for v in scores.iter_mut() {
            *v = round4(*v);
            *v = v.max(-1.0).min(1.0);
        }
        Ok(MostSimilar {
            keys,
            best_rows,
            scores,
        })
    }

    /// `data[filled] / norms` with `norms[norms == 0] = 1` (per-row L2).
    /// Division (not reciprocal multiply) to keep numpy's exact f32 rounding.
    fn normalized_rows(&self, filled: &[u64]) -> Result<Array2<f32>> {
        let width = self.data.ncols();
        let mut out = Array2::<f32>::zeros((filled.len(), width));
        for (i, &row) in filled.iter().enumerate() {
            let src = self.data.row(row as usize);
            let mut norm = f32::sqrt(src.iter().map(|v| v * v).sum::<f32>());
            if norm == 0.0 {
                norm = 1.0;
            }
            for c in 0..width {
                out[[i, c]] = src[c] / norm;
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------
    // Serialization (Vocab.vectors.to_disk / from_disk wiring)
    // ------------------------------------------------------------------

    /// `Vectors.to_disk` (vectors.pyx): writes `strings` (JSON list, when
    /// not excluded), `vectors` (npy `<f4`, C-order), `key2row` (msgpack
    /// int map, `{}` for floret) and `vectors.cfg` (JSON via `_get_cfg`:
    /// `{"mode": "default"}`, or mode + floret settings for floret).
    /// The v2-legacy `keys` npy is read by `from_disk` but not written
    /// (v3 packages do not ship it).
    pub fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        std::fs::create_dir_all(path)?;
        if !exclude.contains(&"strings") {
            if let Some(store) = &self.strings {
                std::fs::write(path.join("strings.json"), store.to_strings_json())?;
            }
        }
        if !exclude.contains(&"vectors") {
            let p = path.join("vectors");
            ndarray_npy::write_npy(&p, &self.data).map_err(|e| Error::Npy(e.to_string()))?;
        }
        if !exclude.contains(&"key2row") {
            let mut buf = Vec::new();
            msgpack::write_u64_map(&mut buf, &self.key2row)?;
            std::fs::write(path.join("key2row"), &buf)?;
        }
        if !exclude.contains(&"vectors.cfg") {
            // srsly.write_json formats without spaces; value-equivalent JSON.
            std::fs::write(path.join("vectors.cfg"), serde_json::to_vec(&self.get_cfg())?)?;
        }
        Ok(())
    }

    /// `Vectors._get_cfg` (vectors.pyx): the `vectors.cfg` JSON payload.
    fn get_cfg(&self) -> serde_json::Value {
        match self.mode {
            Mode::Default => serde_json::json!({ "mode": "default" }),
            Mode::Floret => serde_json::json!({
                "mode": "floret",
                "minn": self.minn,
                "maxn": self.maxn,
                "hash_count": self.hash_count,
                "hash_seed": self.hash_seed,
                "bow": self.bow,
                "eow": self.eow,
                "attr": self.attr,
            }),
        }
    }

    /// `Vectors._set_cfg` (vectors.pyx): apply a parsed `vectors.cfg`
    /// (defaults mirror the Python: minn/maxn 0, hash_count 0, hash_seed
    /// 0, bow "<", eow ">", attr ORTH = 65; an unknown mode raises the
    /// E202-style error — Python's `Mode(...)` raises a plain ValueError
    /// here).
    fn set_cfg(&mut self, cfg: &std::collections::HashMap<String, serde_json::Value>) -> Result<()> {
        let mode = cfg.get("mode").and_then(|m| m.as_str()).unwrap_or("default");
        self.mode = match mode {
            "default" => Mode::Default,
            "floret" => Mode::Floret,
            other => return Err(Error::InvalidMode(other.to_string())),
        };
        self.minn = cfg.get("minn").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        self.maxn = cfg.get("maxn").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        self.hash_count = cfg.get("hash_count").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        self.hash_seed = cfg.get("hash_seed").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        self.bow = cfg
            .get("bow")
            .and_then(|v| v.as_str())
            .unwrap_or("<")
            .to_string();
        self.eow = cfg
            .get("eow")
            .and_then(|v| v.as_str())
            .unwrap_or(">")
            .to_string();
        self.attr = cfg.get("attr").and_then(|v| v.as_u64()).unwrap_or(ORTH_ATTR);
        Ok(())
    }

    /// `Vectors.from_disk` (vectors.pyx): loads `strings` (strings.json,
    /// when not excluded), `vectors`, `keys`, `key2row` and `vectors.cfg`
    /// when present (missing files are skipped like the `path.exists()`
    /// guards, serializer order as in vectors.pyx). `keys` (row-aligned
    /// key npy) is applied via `add(key, row=i)` — a no-op for floret
    /// tables — before `key2row` replaces the mapping wholesale. The
    /// floret cfg (mode/minn/maxn/hash_count/hash_seed/bow/eow/attr) is
    /// applied by `_set_cfg` semantics.
    pub fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        // strings (Vocab.from_disk passes exclude=["strings"], so model
        // packages load the store separately; a standalone from_disk
        // picks up strings.json next to the table)
        if !exclude.contains(&"strings") {
            let p = path.join("strings.json");
            if p.exists() {
                let bytes = std::fs::read(&p)?;
                let store = StringStore::from_strings_json(&bytes)
                    .map_err(|e| Error::Json(e.to_string()))?;
                self.strings = Some(Arc::new(store));
            }
        }
        // vectors
        if !exclude.contains(&"vectors") {
            let p = path.join("vectors");
            if p.exists() {
                let data: Array2<f32> = Array2::read_npy(std::fs::File::open(&p)?)
                    .map_err(|e| Error::Npy(format!("{}: {e}", p.display())))?;
                self.data = data;
            }
        }
        // keys (v2 legacy; absent in v3 packages; floret `add` no-ops)
        if !exclude.contains(&"keys") {
            let p = path.join("keys");
            if p.exists() {
                let keys: Vec<u64> = {
                    let arr: ndarray::Array1<u64> =
                        ndarray::Array1::read_npy(std::fs::File::open(&p)?)
                            .map_err(|e| Error::Npy(format!("{}: {e}", p.display())))?;
                    arr.to_vec()
                };
                self.key2row.clear();
                self.key_index.clear();
                for (i, key) in keys.iter().enumerate() {
                    self.add(*key, None, Some(i as u64))?;
                }
            }
        }
        // key2row
        if !exclude.contains(&"key2row") {
            let p = path.join("key2row");
            if p.exists() {
                let bytes = std::fs::read(&p)?;
                let pairs = msgpack::read_u64_map(&bytes)?;
                self.key2row = pairs;
                self.key_index.clear();
                for (pos, &(key, _)) in self.key2row.iter().enumerate() {
                    self.key_index.insert(key, pos);
                }
            }
        }
        // vectors.cfg
        if !exclude.contains(&"vectors.cfg") {
            let p = path.join("vectors.cfg");
            if p.exists() {
                let cfg: std::collections::HashMap<String, serde_json::Value> =
                    serde_json::from_slice(&std::fs::read(&p)?)?;
                self.set_cfg(&cfg)?;
            }
        }
        self.sync_unset();
        Ok(())
    }
}

/// `xp.dot(batch, vectors.T)` after L2-normalizing the batch rows with the
/// 0-norm -> 1 guard (`batch_norms[batch_norms == 0] = 1`; numpy divides the
/// batch by the norms). Sequential f32 accumulation stands in for numpy's
/// BLAS sgemm (last-ulp differences only).
fn cosine_batch(batch: &ndarray::ArrayView2<f32>, vectors: &Array2<f32>) -> Array2<f32> {
    let mut out = Array2::<f32>::zeros((batch.nrows(), vectors.nrows()));
    let v_flat = vectors
        .as_slice()
        .expect("vectors table must be contiguous");
    let width = vectors.ncols();
    for (i, q) in batch.rows().into_iter().enumerate() {
        let mut norm = f32::sqrt(q.iter().map(|v| v * v).sum::<f32>());
        if norm == 0.0 {
            norm = 1.0;
        }
        for j in 0..vectors.nrows() {
            let mut acc = 0f32;
            for c in 0..width {
                acc += (q[c] / norm) * v_flat[j * width + c];
            }
            out[[i, j]] = acc;
        }
    }
    out
}

/// Top-n indices by descending score for one query row, standing in for
/// `argpartition(sims, -n)[:, -n:]` + `partition(sims, -n)[:, -n:]`. With
/// distinct scores the selection is identical; ties keep the lowest index
/// first (numpy's order for ties is unspecified).
fn top_n(row: ndarray::ArrayView1<f32>, n: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(n);
    idx.into_iter().map(|i| (i, row[i])).collect()
}

/// numpy `around(x, decimals=4)` for float32: multiply by 1e4, round
/// half-to-even, divide by 1e4 — each step in f32 (1e4 is exact in f32; the
/// multiply/round run through f64 so the half-to-even tie-break is exact).
pub fn round4(x: f32) -> f32 {
    let scaled32 = x * 10000.0f32;
    let r32 = f64::from(scaled32).round_ties_even() as f32;
    r32 / 10000.0f32
}

/// Cosine similarity with the exact token.pyx/doc.pyx/span.pyx formula:
/// `xp.dot(vector, other.vector) / (self.vector_norm * other.vector_norm)`.
/// The norms are computed by the callers (token/span norms accumulate in
/// f32, doc norms in f64, mirroring the Cython sources); the dot accumulates
/// in f64 here so mixed-type pairs stay within ~1e-7 of numpy's f32 BLAS.
pub fn cosine_similarity(v1: &[f32], v2: &[f32], norm1: f64, norm2: f64) -> f64 {
    let n = v1.len().min(v2.len());
    let dot: f64 = (0..n).map(|i| f64::from(v1[i]) * f64::from(v2[i])).sum();
    dot / (norm1 * norm2)
}
