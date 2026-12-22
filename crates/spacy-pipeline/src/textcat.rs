//! Port of `spacy/pipeline/textcat.py` (TextCategorizer — factory "textcat")
//! and `spacy/pipeline/textcat_multilabel.py` (MultiLabel_TextCategorizer —
//! factory "textcat_multilabel"), inference only, spaCy v3.8.21, plus the
//! serialized textcat model graphs of `spacy/ml/models/textcat.py`.
//!
//! Inference is trivial: `set_annotations` writes ALL labels with their raw
//! scores into `doc.cats` (`doc.cats[label] = float(scores[i, j])`) for both
//! factories — exclusive vs multilabel only differs in the model output layer
//! (softmax_activation vs logistic / plain scores). The
//! positive/negative/threshold logic lives in the SCORER (training metrics),
//! not in inference. The empty-batch shortcut
//! (`if not any(len(doc)) -> zeros((n_docs, n_labels))`) is ported.
//!
//! Model graphs (all verified against Python-trained toy packages):
//! - `spacy.TextCatBOW.v2` (SparseLinear.v1) / `.v3` (SparseLinear_v2):
//!   `with_cpu(extract_ngrams >> resizable(sparse_linear))
//!    [>> with_cpu(softmax_activation | logistic)]`. `extract_ngrams` hashes
//!   per-doc ORTH id windows: unigrams verbatim, n-grams via
//!   murmurhash64a(seed 0) over the raw little-endian uint64 window bytes
//!   (thinc `NumpyOps.ngrams`), then numpy `unique(return_counts=True)`
//!   (ascending-key sort) per doc. `sparse_linear` scores each key with TWO
//!   MurmurHash3_x86_32 hashes of the key's 8 little-endian bytes (seeds
//!   0/1) — the murmurhash pip package's 32-bit variant, unrelated to both
//!   the StringStore hash (MurmurHash64A of UTF-8) and thinc's 4-key
//!   HashEmbed hash — mapped as `idx = h % length` (v2) or
//!   `h & (length-1)` (v1), adding `W[..] * count` per class. v1 indexing
//!   uses the (upstream-buggy) transposed layout `W[idx + class]`; v2 the
//!   `W[class * length + idx]` layout. BOW.v3 rounds `length` up to the
//!   next power of two (`2**(length-1).bit_length()`; length < 1 -> E1056).
//! - `spacy.TextCatCNN.v2` = `build_simple_cnn_text_classifier` = the
//!   reduce classifier with reduce_mean only:
//!   `tok2vec >> list2ragged >> reduce_mean >> resizable(softmax | linear)
//!   [>> logistic]`. NO parametric attention (the task brief's "tok2vec +
//!   attention pool" is TextCatEnsemble/LowData, not TextCatCNN).
//! - `spacy.TextCatReduce.v1`: same with a configurable subset of
//!   reduce_first/last/max/mean CONCATenated.
//! - `spacy.TextCatEnsemble.v2`:
//!   `(BOW(no_output_layer) | (tok2vec >> list2ragged >>
//!   ParametricAttention.v1 >> reduce_sum >> residual(maxout >> layernorm >>
//!   dropout))) >> (Softmax | Linear >> Logistic)`.
//! - `spacy.TextCatParametricAttention.v1`:
//!   `tok2vec >> list2ragged >> ParametricAttention_v2(key_transform=Gelu)
//!   >> reduce_sum >> residual(maxout >> layernorm >> dropout) >> output`.
//!   ParametricAttention math (thinc layers/parametricattention*.py):
//!   `K = key_transform(X)` (Gelu.v1 affine + thinc's John-D.Cook erf
//!   approximation, or identity for v1 / noop),
//!   `att = softmax_sequences(K @ Q, lengths)` (CLIP to ±20 — NO max shift —
//!   exp, per-sequence sum, divide), `out = X * att` (Ragged, then
//!   reduce_sum pools to one row per doc).
//!
//! spacy-nn's blob loader rejects these graphs (no sparse_linear /
//! para-attn / reduce_sum / softmax_activation / gelu / with_cpu / resizable
//! leaf-or-wrapper support — spacy-nn is frozen for this crate), so the
//! graph is reconstructed here directly from
//! `spacy_nn::blob::decode_model_bytes`: the BFS walk mirrors spacy-nn's
//! `build_queue` (composed names, backtracking child-count search), leaves
//! build spacy-nn `Layer` values (identical semantics, collapsed back into
//! single `Layer`s whenever a subtree is fully NN-representable), and the
//! textcat-specific nodes live in [`TcLayer`].

use crate::{Doc, Error, Result};
use spacy_nn::{blob, Input, Ints2, Layer};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// TcLayer: textcat graph nodes (spacy-nn layers + textcat-specific leaves)
// ---------------------------------------------------------------------------

/// An intermediate value flowing through [`TcLayer::forward`].
#[derive(Debug, Clone)]
pub enum TcInput {
    /// `List[Doc]` stand-in: per-token feature-id matrices (ORTH column for
    /// extract_ngrams, FeatureExtractor columns for the tok2vec chains).
    Docs(Vec<Ints2>),
    Array2(ndarray::Array2<f32>),
    List2(Vec<ndarray::Array2<f32>>),
    Ragged {
        data: ndarray::Array2<f32>,
        lengths: Vec<usize>,
    },
    /// extract_ngrams output: per-doc unique sorted keys + counts.
    NGrams {
        keys: Vec<u64>,
        vals: Vec<f32>,
        lengths: Vec<i32>,
    },
}

/// A textcat graph node: either a plain spacy-nn layer or one of the layer
/// kinds spacy-nn cannot represent.
#[derive(Debug, Clone)]
pub enum TcLayer {
    Nn(Layer),
    Chain(Vec<TcLayer>),
    Concat(Vec<TcLayer>),
    WithArray {
        inner: Box<TcLayer>,
        pad: usize,
    },
    Residual(Box<TcLayer>),
    /// spacy.ml extract_ngrams (attrs ngram_size, attr=ORTH).
    ExtractNgrams { ngram_size: usize },
    /// thinc SparseLinear.v1/.v2 (attrs v1_indexing; dims nO, length).
    SparseLinear {
        w: Vec<f32>,
        b: Vec<f32>,
        n_o: usize,
        length: usize,
        v1_indexing: bool,
    },
    /// thinc softmax_activation.v1 (row softmax, no affine).
    SoftmaxActivation,
    /// thinc Gelu.v1 (affine + gelu via the D.Cook erf approximation).
    Gelu { w: ndarray::Array2<f32>, b: Vec<f32> },
    /// thinc ParametricAttention.v1 (no key transform).
    ParaAttnV1 { q: Vec<f32> },
    /// thinc ParametricAttention.v2 (optional key_transform subtree).
    ParaAttnV2 {
        q: Vec<f32>,
        key_transform: Option<Box<TcLayer>>,
    },
    /// thinc reduce_sum.
    ReduceSum,
}

impl TcLayer {
    pub fn forward(&self, input: &TcInput) -> Result<TcInput> {
        match self {
            TcLayer::Nn(layer) => {
                let nn_input = match input {
                    TcInput::Docs(docs) => Input::ListInts2(docs.clone()),
                    TcInput::Array2(x) => Input::Array2(x.clone()),
                    TcInput::List2(xs) => Input::List2(xs.clone()),
                    TcInput::Ragged { data, lengths } => Input::Ragged {
                        data: data.clone(),
                        lengths: lengths.clone(),
                    },
                    TcInput::NGrams { .. } => {
                        return Err(Error::Unsupported(
                            "textcat: ngram scores fed to an NN layer".into(),
                        ))
                    }
                };
                match layer.forward(&nn_input)? {
                    Input::Array2(x) => Ok(TcInput::Array2(x)),
                    Input::List2(xs) => Ok(TcInput::List2(xs)),
                    Input::Ragged { data, lengths } => Ok(TcInput::Ragged { data, lengths }),
                    other => Err(Error::Unsupported(format!(
                        "textcat: NN layer produced {} rows (unexpected shape)",
                        other.n_rows()
                    ))),
                }
            }
            TcLayer::Chain(layers) => {
                let mut cur = input.clone();
                for layer in layers {
                    cur = layer.forward(&cur)?;
                }
                Ok(cur)
            }
            TcLayer::Concat(layers) => {
                // thinc concatenate: all children see the same input; textcat
                // concats are fully-reduced cases -> Array2 hstack.
                let mut outs = Vec::with_capacity(layers.len());
                for layer in layers {
                    match layer.forward(input)? {
                        TcInput::Array2(x) => outs.push(x),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "textcat: concatenate child produced {} rows; expected Floats2d",
                                other_shape(&other)
                            )))
                        }
                    }
                }
                Ok(TcInput::Array2(hstack(&outs)?))
            }
            // A textcat-specific leaf (extract_ngrams/sparse_linear/
            // para-attn/softmax_activation/gelu/reduce_sum) never sits under
            // with_array in any real graph — NN-only with_array subtrees are
            // collapsed into Layer::WithArray at build time (exact pad-aware
            // spacy-nn semantics). A non-collapsed WithArray reaching
            // forward is therefore a construction bug.
            TcLayer::WithArray { inner: _, pad: _ } => Err(Error::Unsupported(
                "textcat: with_array over a non-NN subtree (no such graph shape)"
                    .into(),
            )),
            TcLayer::Residual(inner) => match (input, inner.forward(input)?) {
                (TcInput::Array2(x), TcInput::Array2(y)) => Ok(TcInput::Array2(x + y)),
                (TcInput::Ragged { data, lengths }, TcInput::Ragged { data: y, .. }) => {
                    Ok(TcInput::Ragged {
                        data: data + y,
                        lengths: lengths.clone(),
                    })
                }
                (TcInput::List2(xs), TcInput::List2(ys)) => {
                    Ok(TcInput::List2(xs.iter().zip(ys).map(|(x, y)| x + y).collect()))
                }
                _ => Err(Error::Unsupported(
                    "textcat: residual input/output mismatch".into(),
                )),
            },
            TcLayer::ExtractNgrams { ngram_size } => match input {
                TcInput::Docs(docs) => {
                    // ORTH ids travel as the LAST column of the per-doc
                    // matrices (see feature_columns_for — spaCy reads
                    // doc.to_array([ORTH]) inside extract_ngrams; graphs
                    // with a FeatureExtractor share the input matrix, so
                    // the ngram column is appended after the embed columns;
                    // a pure BOW graph's only column IS the ORTH column)
                    let orth_col = docs.first().map_or(0, |d| d.n_cols - 1);
                    let orth_docs: Vec<Ints2> = docs
                        .iter()
                        .map(|d| Ints2 {
                            data: d.column(orth_col),
                            n_cols: 1,
                        })
                        .collect();
                    let ng = extract_ngrams(&orth_docs, *ngram_size);
                    Ok(TcInput::NGrams {
                        keys: ng.keys,
                        vals: ng.vals,
                        lengths: ng.lengths,
                    })
                }
                _ => Err(Error::Unsupported(
                    "textcat: extract_ngrams expects Docs".into(),
                )),
            },
            TcLayer::SparseLinear {
                w,
                b,
                n_o,
                length,
                v1_indexing,
            } => match input {
                TcInput::NGrams {
                    keys,
                    vals,
                    lengths,
                } => Ok(TcInput::Array2(sparse_linear(
                    keys, vals, lengths, w, b, *n_o, *length, *v1_indexing,
                )?)),
                _ => Err(Error::Unsupported(
                    "textcat: sparse_linear expects ngram keys".into(),
                )),
            },
            TcLayer::SoftmaxActivation => match input {
                TcInput::Array2(x) => Ok(TcInput::Array2(softmax_rows(x))),
                _ => Err(Error::Unsupported(
                    "textcat: softmax_activation expects Floats2d".into(),
                )),
            },
            TcLayer::Gelu { w, b } => match input {
                TcInput::Array2(x) => Ok(TcInput::Array2(gelu_forward(x, w, b))),
                TcInput::Ragged { data, lengths } => Ok(TcInput::Ragged {
                    data: gelu_forward(data, w, b),
                    lengths: lengths.clone(),
                }),
                _ => Err(Error::Unsupported(
                    "textcat: gelu expects Floats2d/Ragged".into(),
                )),
            },
            TcLayer::ParaAttnV1 { q } => match input {
                TcInput::Ragged { data, lengths } => Ok(TcInput::Ragged {
                    data: parametric_attention(data, lengths, q, None)?,
                    lengths: lengths.clone(),
                }),
                _ => Err(Error::Unsupported(
                    "textcat: para-attn expects a Ragged".into(),
                )),
            },
            TcLayer::ParaAttnV2 {
                q,
                key_transform,
            } => match input {
                TcInput::Ragged { data, lengths } => {
                    let k = match key_transform {
                        Some(kt) => match kt.forward(&TcInput::Ragged {
                            data: data.clone(),
                            lengths: lengths.clone(),
                        })? {
                            TcInput::Ragged { data, .. } => data,
                            other => {
                                return Err(Error::Unsupported(format!(
                                    "textcat: key_transform produced {} rows",
                                    other_shape(&other)
                                )))
                            }
                        },
                        None => data.clone(),
                    };
                    Ok(TcInput::Ragged {
                        data: parametric_attention(data, lengths, q, Some(&k))?,
                        lengths: lengths.clone(),
                    })
                }
                _ => Err(Error::Unsupported(
                    "textcat: para-attn expects a Ragged".into(),
                )),
            },
            TcLayer::ReduceSum => match input {
                TcInput::Ragged { data, lengths } => Ok(TcInput::Array2(reduce_sum(data, lengths))),
                _ => Err(Error::Unsupported(
                    "textcat: reduce_sum expects a Ragged".into(),
                )),
            },
        }
    }

    /// Collapse a pure-NN subtree back into a single spacy-nn layer (so the
    /// tok2vec chains keep spacy-nn's exact forward semantics).
    fn as_nn(&self) -> Option<Layer> {
        match self {
            TcLayer::Nn(l) => Some(l.clone()),
            TcLayer::Chain(xs) => Some(Layer::Chain(
                xs.iter().map(|l| l.as_nn()).collect::<Option<Vec<_>>>()?,
            )),
            TcLayer::Concat(xs) => Some(Layer::Concat(
                xs.iter().map(|l| l.as_nn()).collect::<Option<Vec<_>>>()?,
            )),
            TcLayer::WithArray { inner, pad } => Some(Layer::WithArray {
                inner: Box::new(inner.as_nn()?),
                pad: *pad,
            }),
            TcLayer::Residual(inner) => Some(Layer::Residual(Box::new(inner.as_nn()?))),
            _ => None,
        }
    }
}

fn other_shape(t: &TcInput) -> String {
    match t {
        TcInput::Docs(d) => format!("Docs({})", d.len()),
        TcInput::Array2(x) => format!("Array2({}x{})", x.nrows(), x.ncols()),
        TcInput::List2(xs) => format!("List2({})", xs.len()),
        TcInput::Ragged { data, .. } => format!("Ragged({} rows)", data.nrows()),
        TcInput::NGrams { keys, .. } => format!("NGrams({} keys)", keys.len()),
    }
}

/// One-line shape descriptor of a graph (debug/parity aid).
pub fn shape_of(layer: &TcLayer) -> String {
    match layer {
        TcLayer::Nn(_) => "Nn".to_string(),
        TcLayer::Chain(xs) => format!("Chain({})", xs.len()),
        TcLayer::Concat(xs) => format!("Concat({})", xs.len()),
        TcLayer::WithArray { .. } => "WithArray".to_string(),
        TcLayer::Residual(_) => "Residual".to_string(),
        TcLayer::ExtractNgrams { .. } => "ExtractNgrams".to_string(),
        TcLayer::SparseLinear { .. } => "SparseLinear".to_string(),
        TcLayer::SoftmaxActivation => "SoftmaxActivation".to_string(),
        TcLayer::Gelu { .. } => "Gelu".to_string(),
        TcLayer::ParaAttnV1 { .. } => "ParaAttnV1".to_string(),
        TcLayer::ParaAttnV2 { .. } => "ParaAttnV2".to_string(),
        TcLayer::ReduceSum => "ReduceSum".to_string(),
    }
}

fn hstack(parts: &[ndarray::Array2<f32>]) -> Result<ndarray::Array2<f32>> {
    let rows = parts.first().map_or(0, |p| p.nrows());
    let cols: usize = parts.iter().map(|p| p.ncols()).sum();
    let mut out = ndarray::Array2::<f32>::zeros((rows, cols));
    let mut col = 0usize;
    for p in parts {
        if p.nrows() != rows {
            return Err(Error::BadModel("textcat concatenate: row mismatch".into()));
        }
        for r in 0..rows {
            for c in 0..p.ncols() {
                out[[r, col + c]] = p[[r, c]];
            }
        }
        col += p.ncols();
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Math ops (thinc NumpyOps semantics, float32)
// ---------------------------------------------------------------------------

/// `ops.ngrams(n, unigrams)`: murmurhash64a(seed 0) over the raw LE bytes of
/// each window of `n` uint64 ids. For n > 1 a doc shorter than n yields no
/// ngrams (Python CRASHES on empty docs here — thinc indexes keys[0] of the
/// empty buffer — see the module docs; the port degrades gracefully).
fn ngram_hashes(n: usize, unigrams: &[u64]) -> Vec<u64> {
    if n < 1 || unigrams.len() < n {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(unigrams.len() - n + 1);
    let mut buf = Vec::with_capacity(n * 8);
    for window in unigrams.windows(n) {
        buf.clear();
        for key in window {
            buf.extend_from_slice(&key.to_le_bytes());
        }
        out.push(spacy_strings::murmurhash64a(&buf, 0));
    }
    out
}

/// `extract_ngrams` forward: per doc, unigrams + ngrams for n = 2..size,
/// then `xp.unique(keys, return_counts=True)` (ascending key sort).
fn extract_ngrams(docs: &[Ints2], ngram_size: usize) -> TcNgrams {
    let mut keys: Vec<u64> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let unigrams = if doc.n_cols >= 1 {
            doc.column(0)
        } else {
            Vec::new()
        };
        let mut sorted = unigrams.clone();
        for n in 2..=ngram_size.max(1) {
            sorted.extend(ngram_hashes(n, &unigrams));
        }
        sorted.sort_unstable();
        let mut unique: Vec<u64> = Vec::new();
        let mut counts: Vec<u64> = Vec::new();
        for k in sorted {
            if unique.last() == Some(&k) {
                *counts.last_mut().unwrap() += 1;
            } else {
                unique.push(k);
                counts.push(1);
            }
        }
        keys.extend(&unique);
        vals.extend(counts.iter().map(|&c| c as f32));
        lengths.push(unique.len() as i32);
    }
    TcNgrams {
        keys,
        vals,
        lengths,
    }
}

/// extract_ngrams output: per-doc unique sorted keys + counts.
struct TcNgrams {
    keys: Vec<u64>,
    vals: Vec<f32>,
    lengths: Vec<i32>,
}

/// MurmurHash3_x86_32 over an 8-byte LE uint64 key (thinc
/// sparselinear.pyx::MurmurHash3_x86_32_uint64 — two 4-byte LE words,
/// length 8 finalization). This is the `murmurhash` pip package's 32-bit
/// x86 variant.
fn murmur3_x86_32_u64(key: u64, seed: u32) -> u32 {
    let mut h1 = seed;
    const C1: u32 = 0xcc9e2d51;
    const C2: u32 = 0x1b873593;
    let mut k1 = (key & 0xffff_ffff) as u32;
    k1 = k1.wrapping_mul(C1);
    k1 = k1.rotate_left(15);
    k1 = k1.wrapping_mul(C2);
    h1 ^= k1;
    h1 = h1.rotate_left(13);
    h1 = h1.wrapping_mul(5).wrapping_add(0xe654_6b64);
    let mut k2 = (key >> 32) as u32;
    k2 = k2.wrapping_mul(C1);
    k2 = k2.rotate_left(15);
    k2 = k2.wrapping_mul(C2);
    h1 ^= k2;
    h1 = h1.rotate_left(13);
    h1 = h1.wrapping_mul(5).wrapping_add(0xe654_6b64);
    h1 ^= 8; // length in bytes
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^= h1 >> 16;
    h1
}

/// thinc SparseLinear forward: scores start at `b`; each key adds
/// W[idx]*count for the seed-0 and seed-1 index (in numpy-unique order).
#[allow(clippy::too_many_arguments)]
fn sparse_linear(
    keys: &[u64],
    vals: &[f32],
    lengths: &[i32],
    w: &[f32],
    b: &[f32],
    n_o: usize,
    length: usize,
    v1_indexing: bool,
) -> Result<ndarray::Array2<f32>> {
    let batch = lengths.len();
    let mut scores = ndarray::Array2::<f32>::zeros((batch, n_o));
    let mut i = 0usize;
    for row in 0..batch {
        for c in 0..n_o {
            scores[[row, c]] = b.get(c).copied().unwrap_or(0.0);
        }
        let n_keys = lengths[row] as usize;
        for k in 0..n_keys {
            let key = keys[i + k];
            let value = vals[i + k];
            let hash1 = murmur3_x86_32_u64(key, 0);
            let hash2 = murmur3_x86_32_u64(key, 1);
            let (idx1, idx2) = if v1_indexing {
                (hash1 & (length as u32 - 1), hash2 & (length as u32 - 1))
            } else {
                (hash1 % length as u32, hash2 % length as u32)
            };
            for clas in 0..n_o {
                if v1_indexing {
                    scores[[row, clas]] += w[(idx1 as usize) + clas] * value;
                    scores[[row, clas]] += w[(idx2 as usize) + clas] * value;
                } else {
                    scores[[row, clas]] += w[clas * length + idx1 as usize] * value;
                    scores[[row, clas]] += w[clas * length + idx2 as usize] * value;
                }
            }
        }
        i += n_keys;
    }
    Ok(scores)
}

/// `ops.softmax(axis=-1)`: max-shift, exp, normalize (NO clip).
fn softmax_rows(x: &ndarray::Array2<f32>) -> ndarray::Array2<f32> {
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for v in row.iter_mut() {
            let e = (*v - max).exp();
            *v = e;
            sum += e;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
    out
}

/// thinc Gelu.v1 forward: affine + `X * 0.5 * (1 + erf(X/sqrt(2)))` with the
/// D.Cook erf polynomial (numpy computes in f64 then casts back; the f64
/// intermediate matches that within f32 rounding).
fn gelu_forward(x: &ndarray::Array2<f32>, w: &ndarray::Array2<f32>, b: &[f32]) -> ndarray::Array2<f32> {
    let mut y = ndarray::Array2::<f32>::zeros(x.dim());
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            let mut acc = b.get(j).copied().unwrap_or(0.0);
            for k in 0..x.ncols() {
                acc += x[[i, k]] * w[[j, k]];
            }
            y[[i, j]] = acc;
        }
    }
    for v in y.iter_mut() {
        *v = gelu_elem(*v);
    }
    y
}

fn gelu_elem(x: f32) -> f32 {
    // thinc ops.gaussian_cdf: 0.5 * (1 + erf(INV_SQRT2 * x)); erf = the
    // johndcook.com polynomial approximation. numpy evaluates the whole
    // thing in float32 (scalar*array promotion keeps f32), so every step
    // here is f32 as well.
    let xi = std::f32::consts::FRAC_1_SQRT_2 * x;
    let sign: f32 = if xi < 0.0 { -1.0 } else { 1.0 };
    let ax = xi.abs();
    const A1: f32 = 0.254829592;
    const A2: f32 = -0.284496736;
    const A3: f32 = 1.421413741;
    const A4: f32 = -1.453152027;
    const A5: f32 = 1.061405429;
    const P: f32 = 0.3275911;
    let t = 1.0 / (1.0 + P * ax);
    let y = 1.0 - (((((A5 * t + A4) * t) + A3) * t + A2) * t + A1) * t * (-ax * ax).exp();
    let cdf = 0.5 * (1.0 + sign * y);
    x * cdf
}

/// `ops.softmax_sequences(Xs @ Q, lengths)`: clip ±20 (no max shift), exp,
/// per-sequence sum, divide; then `output = X * att` (or K * att with the
/// precomputed attention — the same multiply either way).
fn parametric_attention(
    x: &ndarray::Array2<f32>,
    lengths: &[usize],
    q: &[f32],
    key: Option<&ndarray::Array2<f32>>,
) -> Result<ndarray::Array2<f32>> {
    let k = key.unwrap_or(x);
    let width = k.ncols();
    if q.len() != width {
        return Err(Error::BadModel(format!(
            "parametric attention Q len {} != input width {width}",
            q.len()
        )));
    }
    // attention = gemm(K, Q) then softmax per sequence
    let mut att = ndarray::Array2::<f32>::zeros((k.nrows(), 1));
    for (i, row) in k.rows().into_iter().enumerate() {
        let mut acc = 0f32;
        for (c, &v) in row.iter().enumerate() {
            acc += v * q[c];
        }
        att[[i, 0]] = acc;
    }
    for v in att.iter_mut() {
        *v = v.clamp(-20.0, 20.0);
    }
    // per-sequence sums (reduce_sum) then broadcast divide
    let mut sums = vec![0f32; lengths.len()];
    let mut offset = 0usize;
    for (si, &len) in lengths.iter().enumerate() {
        for r in offset..offset + len {
            sums[si] += att[[r, 0]].exp();
        }
        offset += len;
    }
    let mut offset = 0usize;
    for (si, &len) in lengths.iter().enumerate() {
        for r in offset..offset + len {
            att[[r, 0]] = att[[r, 0]].exp() / sums[si];
        }
        offset += len;
    }
    // output = X * attention
    let mut out = x.clone();
    for (i, mut row) in out.rows_mut().into_iter().enumerate() {
        let a = att[[i, 0]];
        for v in row.iter_mut() {
            *v *= a;
        }
    }
    Ok(out)
}

/// `ops.reduce_sum`: one row per sequence; empty sequences -> 0.
fn reduce_sum(data: &ndarray::Array2<f32>, lengths: &[usize]) -> ndarray::Array2<f32> {
    let width = data.ncols();
    let mut out = ndarray::Array2::<f32>::zeros((lengths.len(), width));
    let mut offset = 0usize;
    for (i, &len) in lengths.iter().enumerate() {
        for r in offset..offset + len {
            for c in 0..width {
                out[[i, c]] += data[[r, c]];
            }
        }
        offset += len;
    }
    out
}

// ---------------------------------------------------------------------------
// Blob graph reconstruction (mirrors spacy-nn blob.rs build_queue + build_leaf)
// ---------------------------------------------------------------------------

fn unwrap_name<'a>(name: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = name.strip_prefix(prefix)?.strip_suffix(')')?;
    let mut depth = 1i32;
    for c in rest.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return None;
        }
    }
    if depth == 1 {
        Some(rest)
    } else {
        None
    }
}

fn is_leaf_form(name: &str) -> bool {
    for c in name.chars() {
        match c {
            '(' => return false,
            ')' => return false,
            '>' => return false,
            '|' => return false,
            _ => {}
        }
    }
    true
}

fn join_blob_names(nodes: &[blob::NodeBlob], sep: &str) -> String {
    nodes
        .iter()
        .map(|n| n.name.as_str())
        .collect::<Vec<_>>()
        .join(sep)
}

/// thinc serializes HashEmbed(column=...) as chain(ints_getitem, hashembed)
/// with the index attr dropped; recover the column from the sibling.
fn fixup_ints_getitem(layers: &mut [TcLayer]) {
    if layers.len() == 2 {
        let col = match (&layers[0], &layers[1]) {
            (
                TcLayer::Nn(Layer::IntsGetItem { column: None }),
                TcLayer::Nn(Layer::HashEmbed {
                    column: Some(c), ..
                }),
            ) => Some(*c),
            _ => None,
        };
        if let Some(c) = col {
            if let TcLayer::Nn(Layer::IntsGetItem { column }) = &mut layers[0] {
                *column = Some(c);
            }
        }
    }
}

/// Build the textcat layer tree from the decoded blob (BFS node order +
/// composed names; same child-count backtracking as spacy-nn's build_queue,
/// extended with the with_cpu/resizable wrappers and the textcat leaves).
fn build_tc_queue(blob: &blob::BlobModel, queue: &[usize], next: usize) -> Result<(Vec<TcLayer>, usize)> {
    if queue.is_empty() {
        return Ok((Vec::new(), next));
    }
    let pos = queue[0];
    let info = &blob.nodes[pos];
    let name = info.name.as_str();
    let rest = &queue[1..];

    // Single-child wrappers. with_cpu/resizable are passthroughs at
    // inference; with_array/residual/with_getitem mirror spacy-nn.
    for (prefix, wrap) in [
        ("with_array(", 0usize),
        ("residual(", 1usize),
        ("with_getitem(", 2usize),
        ("with_cpu(", 3usize),
        ("resizable(", 4usize),
    ] {
        if let Some(inner) = unwrap_name(name, prefix) {
            if next >= blob.nodes.len() || blob.nodes[next].name != inner {
                return Err(Error::BadModel(format!(
                    "textcat wrapper {name:?} child mismatch at slot {next}"
                )));
            }
            let mut deeper_queue = rest.to_vec();
            deeper_queue.push(next);
            let (mut layers, next2) = build_tc_queue(blob, &deeper_queue, next + 1)?;
            let child = layers.pop().ok_or_else(|| {
                Error::BadModel("textcat wrapper child build failed".into())
            })?;
            let layer = match wrap {
                0 => {
                    let pad = info.attr_i64("pad").unwrap_or(0).max(0) as usize;
                    match child.as_nn() {
                        Some(nn) => TcLayer::Nn(Layer::WithArray {
                            inner: Box::new(nn),
                            pad,
                        }),
                        None => TcLayer::WithArray {
                            inner: Box::new(child),
                            pad,
                        },
                    }
                }
                1 => match child.as_nn() {
                    Some(nn) => TcLayer::Nn(Layer::Residual(Box::new(nn))),
                    None => TcLayer::Residual(Box::new(child)),
                },
                2 => match child.as_nn() {
                    Some(nn) => TcLayer::Nn(Layer::WithGetItem {
                        idx: info.attr_i64("idx").unwrap_or(0).max(0) as usize,
                        inner: Box::new(nn),
                    }),
                    None => {
                        return Err(Error::BadModel(
                            "textcat: with_getitem over a non-NN subtree".into(),
                        ))
                    }
                },
                // with_cpu / resizable: passthrough
                _ => child,
            };
            layers.insert(0, layer);
            return Ok((layers, next2));
        }
    }

    // Leaf-form names have no children (para-attn with a key_transform
    // wrapper is handled below — its child is named via refs).
    if is_leaf_form(name) && !(name == "para-attn" && info.refs.iter().any(|(k, _)| k == "key_transform")) {
        let (mut layers, next2) = build_tc_queue(blob, rest, next)?;
        layers.insert(0, build_tc_leaf(info)?);
        return Ok((layers, next2));
    }

    // para-attn (ParametricAttention_v2) with a key_transform child: the
    // child occupies the next BFS slot (a noop or gelu leaf).
    if name == "para-attn"
        && info.refs.iter().any(|(k, _)| k == "key_transform")
    {
        if next >= blob.nodes.len() {
            return Err(Error::BadModel("textcat: para-attn key_transform slot out of range".into()));
        }
        let mut deeper_queue = rest.to_vec();
        deeper_queue.push(next);
        let (mut layers, next2) = build_tc_queue(blob, &deeper_queue, next + 1)?;
        let child = layers.pop().ok_or_else(|| {
            Error::BadModel("textcat: para-attn key_transform build failed".into())
        })?;
        let q = info
            .param("Q")
            .ok_or_else(|| Error::BadModel("para-attn node missing param Q".into()))?
            .to_f32_vec()?;
        let layer = TcLayer::ParaAttnV2 {
            q,
            key_transform: Some(Box::new(child)),
        };
        layers.insert(0, layer);
        return Ok((layers, next2));
    }

    // Composites: choose k and separator so the children blob names join to
    // the node name, then recurse (deeper failures backtrack).
    let max_k = blob.nodes.len().saturating_sub(next).min(64);
    for k in 2..=max_k {
        if next + k > blob.nodes.len() {
            break;
        }
        for sep in [">>", "|"] {
            if join_blob_names(&blob.nodes[next..next + k], sep) != name {
                continue;
            }
            let child_slots: Vec<usize> = (next..next + k).collect();
            let mut deeper_queue = rest.to_vec();
            deeper_queue.extend_from_slice(&child_slots);
            let (mut layers, next2) = match build_tc_queue(blob, &deeper_queue, next + k) {
                Ok(r) => r,
                Err(_) => continue,
            };
            if layers.len() < k {
                continue;
            }
            let mut children = layers.split_off(layers.len() - k);
            // collapse pure-NN composite subtrees to spacy-nn layers
            let layer = if sep == ">>" {
                fixup_ints_getitem(&mut children);
                match children
                    .iter()
                    .map(|l| l.as_nn())
                    .collect::<Option<Vec<_>>>()
                {
                    Some(nn) => TcLayer::Nn(Layer::Chain(nn)),
                    None => TcLayer::Chain(children),
                }
            } else {
                match children
                    .iter()
                    .map(|l| l.as_nn())
                    .collect::<Option<Vec<_>>>()
                {
                    Some(nn) => TcLayer::Nn(Layer::Concat(nn)),
                    None => TcLayer::Concat(children),
                }
            };
            layers.insert(0, layer);
            return Ok((layers, next2));
        }
    }

    Err(Error::BadModel(format!(
        "textcat: cannot reconstruct node {pos} ({name:?}) at slot {next}"
    )))
}

/// Build a leaf. spacy-nn-representable leaves construct the matching
/// `Layer` values (same param layout as spacy-nn blob.rs build_leaf);
/// textcat-specific leaves build TcLayer variants.
fn build_tc_leaf(info: &blob::NodeBlob) -> Result<TcLayer> {
    let params = |key: &str| -> Result<&blob::NpyValue> {
        info.param(key)
            .ok_or_else(|| Error::BadModel(format!("textcat node {:?} missing param {key:?}", info.name)))
    };
    match info.name.as_str() {
        "extract_ngrams" => {
            let ngram_size = info
                .attr_i64("ngram_size")
                .ok_or_else(|| Error::BadModel("extract_ngrams missing ngram_size".into()))?
                .max(0) as usize;
            let attr = info.attr_i64("attr").unwrap_or(65);
            if attr != 65 {
                // spaCy attrs.ORTH == 65; the ORTH feature column is what we
                // feed. Any other attr has no Rust column mapping.
                return Err(Error::Unsupported(format!(
                    "textcat: extract_ngrams attr id {attr} != ORTH (65)"
                )));
            }
            Ok(TcLayer::ExtractNgrams { ngram_size })
        }
        "sparse_linear" => {
            let w = params("W")?.to_f32_vec()?;
            let b = params("b")?.to_f32_vec()?;
            let n_o = info
                .dim("nO")
                .ok_or_else(|| Error::BadModel("sparse_linear missing nO dim".into()))?;
            let length = info
                .dim("length")
                .ok_or_else(|| Error::BadModel("sparse_linear missing length dim".into()))?;
            if w.len() != n_o * length {
                return Err(Error::BadModel(format!(
                    "sparse_linear W len {} != nO*length {}",
                    w.len(),
                    n_o * length
                )));
            }
            Ok(TcLayer::SparseLinear {
                w,
                b,
                n_o,
                length,
                v1_indexing: info.attr_bool("v1_indexing").unwrap_or(false),
            })
        }
        "softmax_activation" => Ok(TcLayer::SoftmaxActivation),
        "gelu" => {
            let w = params("W")?.to_array2()?;
            let b = params("b")?.to_f32_vec()?;
            Ok(TcLayer::Gelu { w, b })
        }
        "para-attn" => {
            let q = params("Q")?.to_f32_vec()?;
            Ok(TcLayer::ParaAttnV1 { q })
        }
        "reduce_sum" => Ok(TcLayer::ReduceSum),
        // spacy-nn representable leaves (mirror of blob.rs build_leaf)
        "extract_features" => Ok(TcLayer::Nn(Layer::ExtractFeatures {
            columns: info.attr_str_list("columns").unwrap_or_default(),
        })),
        "list2ragged" => Ok(TcLayer::Nn(Layer::List2Ragged)),
        "ragged2list" => Ok(TcLayer::Nn(Layer::Ragged2List)),
        "list2array" => Ok(TcLayer::Nn(Layer::List2Array)),
        "noop" => Ok(TcLayer::Nn(Layer::Nop)),
        "tok2vec-listener" => Ok(TcLayer::Nn(Layer::Nop)),
        "dropout" => Ok(TcLayer::Nn(Layer::Dropout {
            rate: info.attr_f64("dropout_rate").unwrap_or(0.0) as f32,
        })),
        "ints-getitem" | "floats-getitem" | "array-getitem" => {
            Ok(TcLayer::Nn(Layer::IntsGetItem { column: None }))
        }
        "expand_window" => Ok(TcLayer::Nn(Layer::ExpandWindow {
            window_size: info.attr_i64("window_size").unwrap_or(1).max(0) as usize,
        })),
        "hashembed" => {
            let table = params("E")?.to_array2()?;
            let seed = info
                .attr_i64("seed")
                .ok_or_else(|| Error::BadModel("hashembed node missing seed attr".into()))?;
            let rows = info.dim("nV").unwrap_or(table.nrows());
            let width = info.dim("nO").unwrap_or(table.ncols());
            Ok(TcLayer::Nn(Layer::HashEmbed {
                rows,
                width,
                seed: seed as u32,
                table,
                column: info.attr_i64("column").map(|c| c.max(0) as usize),
            }))
        }
        "maxout" => {
            let w_raw = params("W")?;
            let b_raw = params("b")?;
            let n_o = info
                .dim("nO")
                .ok_or_else(|| Error::BadModel("maxout node missing nO dim".into()))?;
            let n_i = info
                .dim("nI")
                .ok_or_else(|| Error::BadModel("maxout node missing nI dim".into()))?;
            let pieces = info.dim("nP").unwrap_or(1).max(1);
            let w = w_raw.to_array2_reshaped(n_o, pieces * n_i)?;
            let b = b_raw.to_f32_vec()?;
            if b.len() != n_o * pieces {
                return Err(Error::BadModel(format!(
                    "maxout bias length {} != nO*nP {}",
                    b.len(),
                    n_o * pieces
                )));
            }
            Ok(TcLayer::Nn(Layer::Maxout {
                w,
                b,
                nO: n_o,
                nI: n_i,
                pieces,
                window: 1,
            }))
        }
        "layernorm" => Ok(TcLayer::Nn(Layer::LayerNorm {
            gaussian_w: params("G")?.to_f32_vec()?,
            gaussian_b: params("b")?.to_f32_vec()?,
        })),
        "linear" => {
            let w = params("W")?.to_array2()?;
            let b = params("b")?.to_f32_vec()?;
            Ok(TcLayer::Nn(Layer::Linear { w, b }))
        }
        "softmax" => Ok(TcLayer::Nn(Layer::Softmax {
            w: params("W")?.to_array2()?,
            b: params("b")?.to_f32_vec()?,
            normalize: info.attr_bool("softmax_normalize").unwrap_or(true),
            temperature: info.attr_f64("softmax_temperature").unwrap_or(1.0) as f32,
        })),
        "logistic" | "sigmoid_activation" => Ok(TcLayer::Nn(Layer::Logistic)),
        "reduce_first" => Ok(TcLayer::Nn(Layer::ReduceFirst)),
        "reduce_last" => Ok(TcLayer::Nn(Layer::ReduceLast)),
        "reduce_mean" => Ok(TcLayer::Nn(Layer::ReduceMean)),
        "reduce_max" => Ok(TcLayer::Nn(Layer::ReduceMax)),
        "static_vectors" => {
            // spaCy StaticVectors: the vectors table is runtime state,
            // hydrated post-load (see hydrate_static_vectors).
            let w = params("W")?.to_array2()?;
            Ok(TcLayer::Nn(Layer::StaticVectors {
                nO: info.dim("nO").unwrap_or(w.nrows()),
                nM: info.dim("nM").unwrap_or(w.ncols()),
                w,
                vectors: None,
                orth_column: None,
            }))
        }
        other => Err(Error::Unsupported(format!(
            "textcat: unsupported blob leaf {other:?} (attrs: {:?})",
            info.attrs.iter().map(|(k, _)| k).collect::<Vec<_>>()
        ))),
    }
}

/// Deserialize a textcat `model` file into the runnable [`TcLayer`] graph.
pub fn textcat_layer_from_thinc_bytes(bytes: &[u8]) -> Result<TcLayer> {
    let blob = blob::decode_model_bytes(bytes)?;
    if blob.nodes.is_empty() {
        return Err(Error::BadModel("textcat blob has no nodes".into()));
    }
    let (layers, next) = build_tc_queue(&blob, &[0], 1)?;
    if next != blob.nodes.len() {
        return Err(Error::BadModel(format!(
            "textcat graph reconstruction consumed {next} of {} nodes",
            blob.nodes.len()
        )));
    }
    layers
        .into_iter()
        .next()
        .ok_or_else(|| Error::BadModel("empty textcat graph".into()))
}

// ---------------------------------------------------------------------------
// TextCategorizer component
// ---------------------------------------------------------------------------

/// Port of `TextCategorizer` / `MultiLabel_TextCategorizer` (inference).
pub struct TextCategorizer {
    pub name: String,
    /// `self.labels` — model output-column order (component cfg file).
    pub labels: Vec<String>,
    /// `cfg["threshold"]` (0.0 for textcat, 0.5 for textcat_multilabel;
    /// unused at inference — scorer-only).
    pub threshold: f64,
    /// exclusive_classes (softmax activation vs logistic/plain scores).
    pub exclusive_classes: bool,
    pub model: TcLayer,
    /// Feature columns of the embedded FeatureExtractor ("ORTH" for the BOW
    /// graphs), resolved once at load.
    feature_columns: Vec<String>,
}

impl TextCategorizer {
    /// Build from a loaded [`TcLayer`] + parsed config (the load-time analog
    /// of `make_textcat` / `make_multilabel_textcat`; the pipe cfg file
    /// supplies the label list in model order).
    pub fn new(
        name: &str,
        factory: &str,
        config: &crate::Config,
        cfg_json: &serde_json::Value,
        model: TcLayer,
    ) -> Result<TextCategorizer> {
        let section = format!("components.{name}");
        let labels: Vec<String> = cfg_json
            .get("labels")
            .and_then(|l| l.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let threshold = match config.get(&section, "threshold") {
            Some(crate::ConfigValue::Float(f)) => *f,
            Some(crate::ConfigValue::Int(i)) => *i as f64,
            Some(crate::ConfigValue::Null) | None => {
                if factory == "textcat_multilabel" {
                    0.5
                } else {
                    0.0
                }
            }
            _ => {
                return Err(Error::BadConfig(format!(
                    "textcat '{name}': threshold must be a float or None"
                )))
            }
        };
        let feature_columns = feature_columns_for(&model)?;
        Ok(TextCategorizer {
            name: name.to_string(),
            labels,
            threshold,
            exclusive_classes: factory != "textcat_multilabel",
            model,
            feature_columns,
        })
    }

    /// `predict`: empty-batch shortcut first (`if not any(len(doc))` returns
    /// a zeros matrix), then the model forward.
    pub fn predict(&self, docs: &[&Doc]) -> Result<ndarray::Array2<f32>> {
        if !docs.iter().any(|d| d.len() > 0) {
            return Ok(ndarray::Array2::<f32>::zeros((docs.len(), self.labels.len())));
        }
        let input = TcInput::Docs(
            docs.iter()
                .map(|d| crate::nn_seam::feature_ids(d, &self.feature_columns))
                .collect::<Result<Vec<_>>>()?,
        );
        match self.model.forward(&input)? {
            TcInput::Array2(scores) => Ok(scores),
            other => Err(Error::Component(format!(
                "textcat model forward returned {}; expected a (n_docs, n_labels) matrix",
                other_shape(&other)
            ))),
        }
    }

    /// `set_annotations`: every label gets its raw score
    /// (`doc.cats[label] = float(scores[i, j])`).
    pub fn set_annotations(&self, doc: &mut Doc, scores: &ndarray::ArrayView2<f32>) {
        for (j, label) in self.labels.iter().enumerate() {
            doc.cats.insert(label.clone(), scores[[0, j]] as f64);
        }
    }
}

impl crate::Pipe for TextCategorizer {
    fn name(&self) -> &str {
        &self.name
    }

    /// `predict` + `set_annotations` for one doc.
    fn process(&self, doc: &mut Doc) -> Result<()> {
        let doc_ref: &Doc = doc;
        let scores = self.predict(std::slice::from_ref(&doc_ref))?;
        if scores.nrows() != 1 {
            return Err(Error::Component(format!(
                "textcat predict returned {} rows for a batch of one",
                scores.nrows()
            )));
        }
        self.set_annotations(doc, &scores.view());
        Ok(())
    }
}

impl From<TextCategorizer> for crate::Component {
    fn from(t: TextCategorizer) -> crate::Component {
        crate::Component::TextCat(t)
    }
}

/// The FeatureExtractor columns of the graph, with extra runtime columns
/// appended: ORTH for StaticVectors graphs (the embed's key ids) and ORTH
/// for graphs with an extract_ngrams node (the BOW branch's ngram input —
/// spaCy reads doc.to_array([ORTH]) inside extract_ngrams at forward time).
/// A graph with NO FeatureExtractor (the pure BOW shape) gets the bare
/// ["ORTH"] column.
fn feature_columns_for(model: &TcLayer) -> Result<Vec<String>> {
    let mut found: Option<Vec<String>> = None;
    fn walk(layer: &TcLayer, found: &mut Option<Vec<String>>) {
        if found.is_some() {
            return;
        }
        match layer {
            TcLayer::Nn(l) => {
                if let Some(cols) = crate::nn_seam::feature_columns(l) {
                    *found = Some(cols);
                }
            }
            TcLayer::Chain(xs) | TcLayer::Concat(xs) => xs.iter().for_each(|l| walk(l, found)),
            TcLayer::WithArray { inner, .. } | TcLayer::Residual(inner) => walk(inner, found),
            _ => {}
        }
    }
    walk(model, &mut found);
    match found {
        Some(mut cols) => {
            if has_static_vectors(model) || has_extract_ngrams(model) {
                cols.push("ORTH".to_string());
            }
            Ok(cols)
        }
        None => Ok(vec!["ORTH".to_string()]),
    }
}

fn has_extract_ngrams(model: &TcLayer) -> bool {
    fn walk(layer: &TcLayer) -> bool {
        match layer {
            TcLayer::ExtractNgrams { .. } => true,
            TcLayer::Chain(xs) | TcLayer::Concat(xs) => xs.iter().any(walk),
            TcLayer::WithArray { inner, .. } | TcLayer::Residual(inner) => walk(inner),
            _ => false,
        }
    }
    walk(model)
}

fn has_static_vectors(model: &TcLayer) -> bool {
    fn walk(layer: &TcLayer) -> bool {
        match layer {
            TcLayer::Nn(l) => l.has_static_vectors(),
            TcLayer::Chain(xs) | TcLayer::Concat(xs) => xs.iter().any(walk),
            TcLayer::WithArray { inner, .. } | TcLayer::Residual(inner) => walk(inner),
            _ => false,
        }
    }
    walk(model)
}

/// Inject the runtime vectors table into every StaticVectors node (same
/// contract as `Layer::set_static_vectors`; called after load — spaCy reads
/// docs[0].vocab.vectors at forward time). The ORTH key ids travel as the
/// extra LAST feature column (see [`feature_columns_for`]).
pub fn hydrate_static_vectors(model: &mut TcLayer, vectors: Arc<spacy_vectors::Vectors>, n_cols: usize) {
    fn walk(layer: &mut TcLayer, vectors: &Arc<spacy_vectors::Vectors>, n_cols: usize) {
        match layer {
            TcLayer::Nn(l) => {
                if l.has_static_vectors() {
                    l.set_static_vectors(vectors.clone(), n_cols);
                }
            }
            TcLayer::Chain(xs) | TcLayer::Concat(xs) => {
                xs.iter_mut().for_each(|l| walk(l, vectors, n_cols))
            }
            TcLayer::WithArray { inner, .. } | TcLayer::Residual(inner) => {
                walk(inner, vectors, n_cols)
            }
            _ => {}
        }
    }
    walk(model, &vectors, n_cols);
}

/// The base FeatureExtractor column count (before the ORTH hydration
/// column is appended; 0 when the graph carries no FeatureExtractor — the
/// BOW graphs). Public for the package.rs hydration glue.
pub fn feature_column_count(model: &TcLayer) -> usize {
    let mut found: Option<Vec<String>> = None;
    fn walk(layer: &TcLayer, found: &mut Option<Vec<String>>) {
        if found.is_some() {
            return;
        }
        match layer {
            TcLayer::Nn(l) => {
                if let Some(cols) = crate::nn_seam::feature_columns(l) {
                    *found = Some(cols);
                }
            }
            TcLayer::Chain(xs) | TcLayer::Concat(xs) => xs.iter().for_each(|l| walk(l, found)),
            TcLayer::WithArray { inner, .. } | TcLayer::Residual(inner) => walk(inner, found),
            _ => {}
        }
    }
    walk(model, &mut found);
    found.map_or(0, |c| c.len())
}
