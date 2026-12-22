//! Floret vector mode: the fastText-derived hashed-bucket lookup
//! (`Vectors.mode == "floret"` in `spacy/vectors.pyx`, spaCy v3.8.21,
//! vendored at vendor/spaCy commit cb8edd439).
//!
//! Format (as shipped in model packages like fi_core_news_md 3.8.0):
//! - `vocab/vectors`: a single `.npy` `<f4` C-order table `(n_rows, dims)`
//!   (NOT an npz — spaCy model packages store the floret bucket table as
//!   one npy array; the P/F npz layout is floret-the-library's own save
//!   format and never reaches `Vectors`).
//! - `vocab/key2row`: msgpack map, always `{}` for floret (n_keys is -1).
//! - `vocab/vectors.cfg`: JSON `{"mode": "floret", "minn", "maxn",
//!   "hash_count", "hash_seed", "bow", "eow", "attr"}` (all int/str fields
//!   written by `Vectors._get_cfg`; `attr` is the global attr id, ORTH=65).
//! - `vocab/strings.json`: the StringStore the keys resolve against.
//!
//! Lookup semantics (`Vectors.get_batch`, floret branch) — for each key:
//! 1. resolve the uint64 hash to its string via the StringStore
//!    (`self.strings.as_string(key)`; missing hash -> E018), empty string
//!    stays empty;
//! 2. if every key in the batch is empty, return a zero matrix;
//! 3. pad the string `<word>` (bow/eow) and build ngrams: the whole padded
//!    word first, then all substrings of length minn..=maxn over unicode
//!    code points (`_get_ngrams`; minn=0 yields `len+1` empty-string
//!    ngrams exactly like the Python);
//! 4. hash each ngram with MurmurHash3_x64_128 (seed `hash_seed`) and
//!    split the 128-bit result into 4 uint32 chunks
//!    `[w1 & 0xffffffff, w1 >> 32, w2 & 0xffffffff, w2 >> 32]`, truncated
//!    to `hash_count` (`_get_ngram_hashes`);
//! 5. map each chunk to a bucket row `h % n_rows` (duplicates NOT
//!    deduplicated — repeated ngrams/chunks count multiple times);
//! 6. mean the gathered rows per key with thinc's `reduce_mean` f32
//!    kernel (`cpu_reduce_mean`/`vec_add` in cpu_kernels.hh): `acc +=
//!    f32(1.0/len) * row` row by row in ngram order, zero-length segments
//!    stay zero. The source is plain mul+add, but the shipped thinc wheel
//!    compiles it with f32 FMA contraction (clang's default
//!    `-ffp-contract=fast`), replicated here with `f32::mul_add` —
//!    verified bit-exact on all 16500 probe dimensions of the real
//!    fi_core_news_md 3.8.0 table and the synthetic fixtures (plain
//!    mul+add drifts by up to ~2e-6). Fixture scripts must serialize the
//!    expected vectors with the stdlib `json` module: srsly/ujson
//!    truncates floats at ~10 decimal places, which re-rounds
//!    small-magnitude values (~1e-4) onto a neighboring f32 and would
//!    show up as phantom 1-5 ulp mismatches.
//!
//! Mode-restricted API (`Vectors.find` / `most_similar` raise E858 in
//! Python): `getitem`/`get_batch`/`contains`/`is_full` work as above;
//! `add` is a no-op returning -1 with a W115 warning.

use std::collections::HashMap;

use ndarray::Array2;

use crate::{Error, Result};

/// MurmurHash3_x64_128 (Austin Appleby, the copy vendored in the
/// `murmurhash` package that spaCy calls as `murmurhash.mrmr.hash128_x64`;
/// github.com/explosion/murmurhash murmurhash/MurmurHash3.cpp). Returns
/// the two `uint64_t` output words `(out[0], out[1])`.
///
/// NOTE this is the pre-SMHasher-variant of the algorithm with three
/// differences from the widely-copied "canonical" x64_128: the body mix
/// constants are `h1*5 + 0x52dce729` / `h2*5 + 0x38495ab5`, the tail also
/// mixes k2 for tails of 9-15 bytes (case 9), and the finalization XORs
/// the length into BOTH h1 and h2.
///
/// Byte order: the reference reads 64-bit blocks little-endian (direct
/// load on x86-64/aarch64 builds of the Python wheel), reproduced with
/// `u64::from_le_bytes`.
pub fn murmurhash3_x64_128(data: &[u8], seed: u32) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;

    let len = data.len();
    let nblocks = len / 16;
    let mut h1 = seed as u64;
    let mut h2 = seed as u64;

    for i in 0..nblocks {
        let mut k1 = u64::from_le_bytes(data[i * 16..i * 16 + 8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(data[i * 16 + 8..i * 16 + 16].try_into().unwrap());

        k1 = k1.wrapping_mul(C1);
        k1 = k1.rotate_left(31);
        k1 = k1.wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(27);
        h1 = h1.wrapping_add(h2);
        h1 = h1.wrapping_mul(5).wrapping_add(0x52dc_e729);

        k2 = k2.wrapping_mul(C2);
        k2 = k2.rotate_left(33);
        k2 = k2.wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2.rotate_left(31);
        h2 = h2.wrapping_add(h1);
        h2 = h2.wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }

    // tail (len & 15 bytes): bytes 8..t fold into k2 (mixed for t >= 9,
    // the `case 9` fall-through) and bytes 0..min(t, 8) into k1 (mixed at
    // `case 1`).
    let tail = &data[nblocks * 16..];
    let t = tail.len();
    let mut k1 = 0u64;
    let mut k2 = 0u64;
    for j in 0..t.saturating_sub(8) {
        k2 ^= (tail[8 + j] as u64) << (8 * j);
    }
    if t > 8 {
        k2 = k2.wrapping_mul(C2);
        k2 = k2.rotate_left(33);
        k2 = k2.wrapping_mul(C1);
        h2 ^= k2;
    }
    for i in 0..t.min(8) {
        k1 ^= (tail[i] as u64) << (8 * i);
    }
    if t > 0 {
        k1 = k1.wrapping_mul(C1);
        k1 = k1.rotate_left(31);
        k1 = k1.wrapping_mul(C2);
        h1 ^= k1;
    }

    h1 ^= len as u64;
    h2 ^= len as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k
}

/// `Vectors._get_ngram_hashes`: MurmurHash3_x64_128 over the UTF-8 bytes
/// with `hash_seed`, split into the 4 uint32 chunks, truncated to
/// `hash_count` (min(hash_count, 4)).
pub fn ngram_hashes(s: &str, hash_seed: u32, hash_count: u32) -> Vec<u32> {
    let (w1, w2) = murmurhash3_x64_128(s.as_bytes(), hash_seed);
    let chunks = [
        (w1 & 0xffff_ffff) as u32,
        (w1 >> 32) as u32,
        (w2 & 0xffff_ffff) as u32,
        (w2 >> 32) as u32,
    ];
    chunks[..(hash_count as usize).min(4)].to_vec()
}

/// `Vectors._get_ngrams`: the padded key (`bow + key + eow`) first, then
/// every substring of length `minn..=maxn` over unicode code points
/// (Python str slicing; `minn == 0` contributes `len+1` empty strings,
/// exactly like the Python). `maxn < minn` yields just the padded key
/// (the Python range is empty).
pub fn ngrams(bow: &str, eow: &str, minn: u32, maxn: u32, key: &str) -> Vec<String> {
    let padded = format!("{bow}{key}{eow}");
    let chars: Vec<char> = padded.chars().collect();
    let mut out = vec![padded];
    for ngram_size in minn..=maxn {
        let n = ngram_size as usize;
        if n > chars.len() {
            // range(0, len - n + 1) is empty for n > len
            continue;
        }
        for start in 0..=(chars.len() - n) {
            out.push(chars[start..start + n].iter().collect());
        }
    }
    out
}

/// The floret branch of `Vectors.get_batch` (vectors.pyx), on already
/// string-resolved keys (`self.strings.as_string(key)` outputs, in input
/// order):
///
/// - all-empty batch -> zero matrix (the `sum(len(key)) == 0` shortcut);
/// - per unique key (Python iterates `tuple(set(keys))`; the segment
///   order does not affect the values): gather `h % n_rows` for every
///   ngram hash chunk (empty key -> empty segment) and reduce with
///   thinc's `reduce_mean` f32 kernel;
/// - reorder to the input key order (`vecs[rows]`).
///
/// Empty-string keys produce zero rows (zero-length segment). An empty
/// table (`n_rows == 0`) errors instead of Python's ZeroDivisionError
/// (`h % data.shape[0]`).
pub fn get_batch_floret(
    data: &Array2<f32>,
    keys: &[&str],
    bow: &str,
    eow: &str,
    minn: u32,
    maxn: u32,
    hash_seed: u32,
    hash_count: u32,
) -> Result<Array2<f32>> {
    let dims = data.ncols();
    if keys.iter().all(|k| k.is_empty()) {
        return Ok(Array2::zeros((keys.len(), dims)));
    }
    if data.nrows() == 0 {
        return Err(Error::Unsupported(
            "floret lookup on an empty vectors table (Python would raise ZeroDivisionError)".into(),
        ));
    }

    // unique keys (first-encounter order; Python: tuple(set(keys))) and
    // the per-input-key segment index
    let mut unique: Vec<&str> = Vec::new();
    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut rows = Vec::with_capacity(keys.len());
    for &k in keys {
        let idx = match index.get(k) {
            Some(&i) => i,
            None => {
                unique.push(k);
                index.insert(k, unique.len() - 1);
                unique.len() - 1
            }
        };
        rows.push(idx);
    }

    let n_rows = data.nrows() as u64;
    let mut indices: Vec<usize> = Vec::new();
    let mut lengths: Vec<usize> = Vec::with_capacity(unique.len());
    for key in &unique {
        let mut seg_len = 0usize;
        if !key.is_empty() {
            for ngram in ngrams(bow, eow, minn, maxn, key) {
                for h in ngram_hashes(&ngram, hash_seed, hash_count) {
                    indices.push((h as u64 % n_rows) as usize);
                    seg_len += 1;
                }
            }
        }
        lengths.push(seg_len);
    }

    // thinc reduce_mean (cpu_kernels.hh cpu_reduce_mean): means start
    // zeroed; per segment `scale = f32(1.0 / length)` (double division
    // narrowed to float), then `means[i] += scale * X[row][i]` row by row.
    // The compiled thinc kernel emits an f32 FMA for the add — replicated
    // with mul_add for bit-exact parity.
    let mut means = Array2::<f32>::zeros((unique.len(), dims));
    let mut cursor = 0usize;
    for (u, &len) in lengths.iter().enumerate() {
        if len > 0 {
            let scale = (1.0f64 / len as f64) as f32;
            for &row in &indices[cursor..cursor + len] {
                let src = data.row(row);
                for c in 0..dims {
                    means[[u, c]] = scale.mul_add(src[c], means[[u, c]]);
                }
            }
        }
        cursor += len;
    }

    // vecs = vecs[rows]: reorder to the input key order
    let mut out = Array2::<f32>::zeros((keys.len(), dims));
    for (i, &u) in rows.iter().enumerate() {
        out.row_mut(i).assign(&means.row(u));
    }
    Ok(out)
}
