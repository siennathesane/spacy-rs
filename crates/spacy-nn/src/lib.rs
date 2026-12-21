//! Thinc inference subset: layer forward passes + model deserialization.
//! Port of thinc v10.0.0 (pinned by spaCy v3.8.21) forward-only, plus the
//! msgpack/npy serialization thinc uses. No autograd, no optimizer.
#![allow(non_snake_case)] // Layer::Maxout{nO, nI} etc. mirror thinc dim names.
//!
//! Sources for the ported math (see the report in git history for details):
//! - serialization: `thinc/model.py::{to_bytes,from_bytes,to_dict,from_dict}`
//!   + `srsly/msgpack/_msgpack_numpy.py`
//! - hashing: `thinc/backends/numpy_ops.pyx::MurmurHash3_x86_128_uint64`
//! - layers: `thinc/layers/{hashembed,maxout,layernorm,linear,softmax,chain,
//!   concatenate,with_array,expand_window,residual,list2ragged,ragged2list,
//!   list2array,array_getitem,dropout,noop}.py`
//! - kernels: `thinc/backends/cpu_kernels.hh::{seq2col,cpu_maxout,
//!   cpu_gather_add}`, `backends/ops.py::{flatten,unflatten,softmax,affine}`
//! - spaCy composites: `spacy/ml/models/tok2vec.py`, `spacy/ml/
//!   _precomputable_affine.py`, `spacy/ml/parser_model.pyx`

pub mod arrays;
pub mod blob;
pub mod hash;
pub mod msgpack;
pub mod ops;
pub mod precompute;

use ndarray::{Array2, Array3};
use spacy_strings::HashT;

use crate::ops::{affine, flatten_with_pad, hstack, layernorm, maxout_rows, seq2col, softmax_rows,
                 unflatten_with_pad};
use crate::precompute::PrecomputableAffine;

/// Flat error type for the thinc inference subset. Hand-rolled on purpose:
/// no anyhow/thiserror, no nested error trees.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Msgpack(String),
    Npy(String),
    Unsupported(String),
    ShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
    BadModel(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Msgpack(e) => write!(f, "msgpack error: {e}"),
            Error::Npy(e) => write!(f, "npy error: {e}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            Error::BadModel(why) => write!(f, "bad model blob: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// An (n_rows, n_cols) uint64 feature matrix (flat, row-major). This is the
/// thinc `Ints1d/Ints2d` equivalent for embedding inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Ints2 {
    pub data: Vec<u64>,
    pub n_cols: usize,
}

impl Ints2 {
    pub fn new(data: Vec<u64>, n_cols: usize) -> Self {
        assert_eq!(
            data.len() % n_cols.max(1),
            0,
            "Ints2 data length must be a multiple of n_cols"
        );
        Ints2 { data, n_cols }
    }

    pub fn n_rows(&self) -> usize {
        if self.n_cols == 0 {
            0
        } else {
            self.data.len() / self.n_cols
        }
    }

    pub fn get(&self, row: usize, col: usize) -> u64 {
        self.data[row * self.n_cols + col]
    }

    /// Extract one column as a flat id vector (`X[:, column]`).
    pub fn column(&self, col: usize) -> Vec<u64> {
        self.data
            .chunks(self.n_cols.max(1))
            .map(|c| c[col])
            .collect()
    }

    pub fn from_rows(rows: &[Vec<u64>]) -> Self {
        let n_cols = rows.first().map_or(0, |r| r.len());
        let mut data = Vec::with_capacity(rows.len() * n_cols);
        for r in rows {
            assert_eq!(r.len(), n_cols, "ragged rows in Ints2::from_rows");
            data.extend_from_slice(r);
        }
        Ints2 { data, n_cols }
    }
}

/// A model input/output. Thinc types map as: Floats2d -> Array2, Ints2d ->
/// Ints2, Ragged -> Ragged/RaggedInts, List[X] -> List2/ListInts2.
#[derive(Debug, Clone)]
pub enum Input {
    /// Dense float batch (N, C).
    Array2(Array2<f32>),
    /// Dense float array (A, B, C) (e.g. padded batches).
    Array3(Array3<f32>),
    /// Int feature matrix (N, n_cols), e.g. hashed token attributes.
    Ints2(Ints2),
    /// Flat int ids (N,) after column selection.
    Ints1(Vec<u64>),
    /// Ragged float sequences: concatenated (N, C) data + per-doc lengths.
    Ragged { data: Array2<f32>, lengths: Vec<usize> },
    /// Ragged int sequences.
    RaggedInts { data: Ints2, lengths: Vec<usize> },
    /// Per-doc (Ni, C) float arrays.
    List2(Vec<Array2<f32>>),
    /// Per-doc (Ni, n_cols) int feature matrices.
    ListInts2(Vec<Ints2>),
    /// Legacy: per-document lists of feature row-ids (single column).
    /// Equivalent to `ListInts2` with n_cols = 1.
    Ids(Vec<Vec<HashT>>),
}

impl Input {
    /// Total row count across the batch, for logging/checks.
    pub fn n_rows(&self) -> usize {
        match self {
            Input::Array2(x) => x.nrows(),
            Input::Array3(x) => x.shape().iter().product::<usize>(),
            Input::Ints2(x) => x.n_rows(),
            Input::Ints1(x) => x.len(),
            Input::Ragged { data, .. } => data.nrows(),
            Input::RaggedInts { data, .. } => data.n_rows(),
            Input::List2(xs) => xs.iter().map(|x| x.nrows()).sum(),
            Input::ListInts2(xs) => xs.iter().map(|x| x.n_rows()).sum(),
            Input::Ids(xs) => xs.iter().map(|x| x.len()).sum(),
        }
    }

    fn as_list_ints2(&self) -> Result<Vec<Ints2>> {
        match self {
            Input::ListInts2(xs) => Ok(xs.clone()),
            Input::Ids(docs) => Ok(docs
                .iter()
                .map(|doc| Ints2 {
                    data: doc.clone(),
                    n_cols: 1,
                })
                .collect()),
            _ => Err(Error::Unsupported(
                "layer expects per-document int feature matrices (ListInts2/Ids)".into(),
            )),
        }
    }
}

/// The layer tree reconstructed from a serialized thinc model. Mirrors
/// thinc `Model` shape but with static dispatch per layer kind.
#[derive(Debug, Clone)]
pub enum Layer {
    /// thinc `Linear`: Y = X @ W^T + b, W stored (nO, nI).
    Linear {
        w: Array2<f32>,
        b: Vec<f32>,
    },
    /// thinc `Maxout`: W stored C-order (nO, pieces*nI); Y[i, o] =
    /// max_p(X[i] . W[o, p] + b[o*pieces + p]), ties -> lowest p.
    /// `window` is metadata only (windowing is ExpandWindow's job).
    Maxout {
        w: Array2<f32>, // (nO, pieces * nI * window)
        b: Vec<f32>,    // (nO * pieces)
        nO: usize,
        nI: usize,
        pieces: usize,
        window: usize,
    },
    /// thinc `LayerNorm`: per-row mean, population variance + 1e-8,
    /// Y = (X - mu) * (var + 1e-8)^(-1/2) * G + b.
    LayerNorm {
        gaussian_w: Vec<f32>,
        gaussian_b: Vec<f32>,
    },
    /// thinc `HashEmbed`: 4 hash keys per id (seed), mod rows, sum table rows.
    /// NOTE: thinc has no max_unseen weighting — that concept does not exist
    /// in thinc v10 and was removed from this variant.
    HashEmbed {
        rows: usize,
        width: usize,
        seed: u32,
        table: Array2<f32>, // (rows, width)
        /// If set, select this column when the input is Ints2.
        column: Option<usize>,
    },
    /// spaCy `MultiHashEmbed` (embedding half only): per-attr HashEmbed with
    /// the exact thinc hash scheme, concatenated. The serialized sm model
    /// uses the decomposed form (chain + concatenate of HashEmbed); this
    /// variant exists for manual construction. Output is List2 (per doc) or
    /// Array2/Ragged depending on input.
    MultiHashEmbed {
        attrs: Vec<String>,
        /// Rows per table, aligned with `attrs`.
        rows: Vec<usize>,
        width: usize,
        /// Kept for API compatibility; equal to rows[0] in spaCy configs.
        embed_size: usize,
        tables: Vec<Array2<f32>>,
        seeds: Vec<u32>,
        columns: Vec<usize>,
    },
    /// thinc `Softmax.v2`: affine, plus row softmax when `normalize` (tagger
    /// and senter sm models serialize normalize=false: plain logits).
    Softmax {
        w: Array2<f32>,
        b: Vec<f32>,
        normalize: bool,
        temperature: f32,
    },
    Chain(Vec<Layer>),
    Concat(Vec<Layer>),
    /// thinc `with_array`: applies `inner` to the flattened (N, C) view of
    /// ragged/list inputs. `pad` inserts zero rows around each doc during
    /// flattening (sm tok2vec encoder uses pad = window_size * depth = 4).
    WithArray {
        inner: Box<Layer>,
        pad: usize,
    },
    /// Passthrough/sink layers (noop, tok2vec-listener at inference: the
    /// caller supplies the upstream tensor).
    Nop,
    /// thinc `ints_getitem((slice(None), column))`.
    IntsGetItem {
        column: Option<usize>,
    },
    /// thinc `expand_window`: seq2col within doc boundaries.
    ExpandWindow {
        window_size: usize,
    },
    /// thinc `residual`: X + inner(X).
    Residual(Box<Layer>),
    /// thinc `Dropout` — identity at inference.
    Dropout {
        rate: f32,
    },
    /// spaCy `FeatureExtractor`: produces per-doc id matrices from Docs.
    /// Forward is identity here — callers supply `ListInts2`/`Ids` directly
    /// (feature ids come from spaCy's Doc.to_array, not from this crate).
    ExtractFeatures {
        columns: Vec<String>,
    },
    /// thinc `list2ragged` / `ragged2list` / `list2array` plumbing.
    List2Ragged,
    Ragged2List,
    List2Array,
    /// spaCy `TransitionModel` (parser/ner root): [tok2vec-chain, lower
    /// PrecomputableAffine, optional upper Linear]. Not runnable through
    /// `forward` — use the parts (see `parser_parts` and
    /// `PrecomputableAffine::hidden_for_states`).
    ParserModel {
        tok2vec: Box<Layer>,
        lower: Box<PrecomputableAffine>,
        upper: Option<Box<Layer>>,
    },
}

impl Layer {
    /// Forward pass. Output is Array2 (B, nO) or 3-d as required by callers.
    pub fn forward(&self, input: &Input) -> Result<Input> {
        match self {
            Layer::Nop => Ok(input.clone()),
            Layer::Dropout { .. } => Ok(input.clone()),
            Layer::ExtractFeatures { .. } => {
                // The caller must pass per-doc int matrices already extracted
                // from Docs; nothing to do here.
                input.as_list_ints2()?;
                Ok(input.clone())
            }
            Layer::List2Ragged => match input {
                Input::List2(docs) => {
                    let lengths: Vec<usize> = docs.iter().map(|d| d.nrows()).collect();
                    Ok(Input::Ragged {
                        data: ops::concat_rows(docs),
                        lengths,
                    })
                }
                Input::ListInts2(docs) => {
                    let lengths: Vec<usize> = docs.iter().map(|d| d.n_rows()).collect();
                    let n_cols = docs.first().map_or(0, |d| d.n_cols);
                    let mut data = Vec::new();
                    for d in docs {
                        data.extend_from_slice(&d.data);
                    }
                    Ok(Input::RaggedInts {
                        data: Ints2 { data, n_cols },
                        lengths,
                    })
                }
                _ => Err(Error::Unsupported("list2ragged expects List2/ListInts2/Ids".into())),
            },
            Layer::Ragged2List => match input {
                Input::Ragged { data, lengths } => Ok(Input::List2(
                    unflatten_with_pad(data, lengths, 0)?,
                )),
                Input::RaggedInts { data, lengths } => Ok(Input::ListInts2(
                    unflatten_ints(data, lengths, 0)?,
                )),
                _ => Err(Error::Unsupported("ragged2list expects Ragged/RaggedInts".into())),
            },
            Layer::List2Array => match input {
                Input::List2(docs) => Ok(Input::Array2(ops::concat_rows(docs))),
                Input::ListInts2(docs) => {
                    let n_cols = docs.first().map_or(0, |d| d.n_cols);
                    let mut data = Vec::new();
                    for d in docs {
                        data.extend_from_slice(&d.data);
                    }
                    Ok(Input::Ints2(Ints2 { data, n_cols }))
                }
                _ => Err(Error::Unsupported("list2array expects List2/ListInts2".into())),
            },
            Layer::IntsGetItem { column } => {
                let col = column.ok_or_else(|| {
                    Error::Unsupported("ints-getitem without a column is not supported".into())
                })?;
                match input {
                    Input::Ints2(x) => Ok(Input::Ints1(x.column(col))),
                    Input::Ints1(_) => Ok(input.clone()),
                    _ => Err(Error::Unsupported(format!(
                        "ints-getitem expects Ints2/Ints1, got {:?}",
                        std::mem::discriminant(input)
                    ))),
                }
            }
            Layer::HashEmbed {
                rows,
                width,
                seed,
                table,
                column,
            } => {
                let _ = rows;
                match input {
                    Input::Ints1(ids) => Ok(Input::Array2(hashembed_embed(table, *width, *seed, ids)?)),
                    Input::Ints2(x) => {
                        let col = column.ok_or_else(|| {
                            Error::Unsupported("HashEmbed on Ints2 needs its column set".into())
                        })?;
                        let ids = x.column(col);
                        Ok(Input::Array2(hashembed_embed(table, *width, *seed, &ids)?))
                    }
                    Input::RaggedInts { data, lengths } => {
                        let col = column.ok_or_else(|| {
                            Error::Unsupported("HashEmbed on RaggedInts needs its column set".into())
                        })?;
                        let ids = data.column(col);
                        let out = hashembed_embed(table, *width, *seed, &ids)?;
                        Ok(Input::Ragged {
                            data: out,
                            lengths: lengths.clone(),
                        })
                    }
                    Input::ListInts2(_) | Input::Ids(_) => {
                        // Per-doc flow: select column per doc, embed per doc.
                        let docs = input.as_list_ints2()?;
                        let mut out = Vec::with_capacity(docs.len());
                        for doc in &docs {
                            let ids = match column {
                                Some(c) => doc.column(*c),
                                None => doc.data.clone(),
                            };
                            out.push(hashembed_embed(table, *width, *seed, &ids)?);
                        }
                        Ok(Input::List2(out))
                    }
                    _ => Err(Error::Unsupported("HashEmbed expects int ids".into())),
                }
            }
            Layer::MultiHashEmbed {
                tables,
                seeds,
                columns,
                ..
            } => {
                if tables.len() != seeds.len() || tables.len() != columns.len() {
                    return Err(Error::BadModel(
                        "MultiHashEmbed tables/seeds/columns length mismatch".into(),
                    ));
                }
                let docs = input.as_list_ints2()?;
                let mut per_doc: Vec<Array2<f32>> = Vec::with_capacity(docs.len());
                for doc in &docs {
                    let mut cols: Vec<Array2<f32>> = Vec::with_capacity(tables.len());
                    for (t, table) in tables.iter().enumerate() {
                        let ids = doc.column(columns[t]);
                        cols.push(hashembed_embed(table, table.ncols(), seeds[t], &ids)?);
                    }
                    per_doc.push(hstack(&cols));
                }
                Ok(Input::List2(per_doc))
            }
            Layer::Maxout {
                w,
                b,
                pieces,
                nO,
                nI,
                ..
            } => {
                let x = expect_array2(input, "maxout")?;
                // thinc reshapes W (nO, nP, nI) -> (nO*nP, nI) in C order and
                // computes Y = X @ W_flat^T. Our stored layout from the blob
                // is (nO, nP*nI); convert to the gemm layout when needed.
                let w_flat = if w.nrows() == *nO && w.ncols() == pieces * nI {
                    let mut g = Array2::<f32>::zeros((*nO * pieces, *nI));
                    for o in 0..*nO {
                        for p in 0..*pieces {
                            for i in 0..*nI {
                                g[[o * pieces + p, i]] = w[[o, p * nI + i]];
                            }
                        }
                    }
                    g
                } else {
                    w.clone()
                };
                let y = affine(&x, &w_flat, b); // (N, nO*pieces)
                let (best, _) = maxout_rows(&y, *nO, *pieces);
                Ok(Input::Array2(best))
            }
            Layer::LayerNorm {
                gaussian_w,
                gaussian_b,
            } => {
                let x = expect_array2(input, "layernorm")?;
                Ok(Input::Array2(layernorm(&x, gaussian_w, gaussian_b)))
            }
            Layer::Linear { w, b } => {
                let x = expect_array2(input, "linear")?;
                Ok(Input::Array2(affine(&x, w, b)))
            }
            Layer::Softmax {
                w,
                b,
                normalize,
                temperature,
            } => {
                let x = expect_array2(input, "softmax")?;
                let mut y = affine(&x, w, b);
                if *normalize {
                    y = softmax_rows(y, *temperature);
                }
                Ok(Input::Array2(y))
            }
            Layer::Chain(layers) => {
                let mut cur = input.clone();
                for layer in layers {
                    cur = layer.forward(&cur)?;
                }
                Ok(cur)
            }
            Layer::Concat(layers) => {
                match input {
                    Input::List2(docs) => {
                        // thinc concatenate._list_forward: flatten each child's
                        // per-doc output, hstack, unflatten by input lengths.
                        let lens: Vec<usize> = docs.iter().map(|d| d.nrows()).collect();
                        let mut flats: Vec<Array2<f32>> = Vec::with_capacity(layers.len());
                        for layer in layers {
                            match layer.forward(input)? {
                                Input::List2(out) => flats.push(ops::concat_rows(&out)),
                                other => {
                                    return Err(Error::Unsupported(format!(
                                        "concatenate child produced {} rows for List2 input",
                                        other.n_rows()
                                    )))
                                }
                            }
                        }
                        let stacked = hstack(&flats);
                        Ok(Input::List2(unflatten_with_pad(&stacked, &lens, 0)?))
                    }
                    Input::Ragged { lengths, .. } => {
                        let mut datas = Vec::with_capacity(layers.len());
                        for layer in layers {
                            match layer.forward(input)? {
                                Input::Ragged { data, .. } => datas.push(data),
                                other => {
                                    return Err(Error::Unsupported(format!(
                                        "concatenate child produced {} rows for Ragged input",
                                        other.n_rows()
                                    )))
                                }
                            }
                        }
                        Ok(Input::Ragged {
                            data: hstack(&datas),
                            lengths: lengths.clone(),
                        })
                    }
                    _ => {
                        // Array/int inputs: children receive the same input,
                        // outputs are hstacked (thinc _array_forward).
                        let mut outs = Vec::with_capacity(layers.len());
                        for layer in layers {
                            match layer.forward(input)? {
                                Input::Array2(out) => outs.push(out),
                                other => {
                                    return Err(Error::Unsupported(format!(
                                        "concatenate child produced {} rows for array input",
                                        other.n_rows()
                                    )))
                                }
                            }
                        }
                        Ok(Input::Array2(hstack(&outs)))
                    }
                }
            }
            Layer::WithArray { inner, pad } => match input {
                Input::Ragged { data, lengths } => {
                    let out = inner.forward(&Input::Array2(data.clone()))?;
                    match out {
                        Input::Array2(out_data) => Ok(Input::Ragged {
                            data: out_data,
                            lengths: lengths.clone(),
                        }),
                        other => Err(Error::Unsupported(format!(
                            "with_array inner produced {} rows (expected Array2)",
                            other.n_rows()
                        ))),
                    }
                }
                Input::RaggedInts { data, lengths } => {
                    let out = inner.forward(&Input::Ints2(data.clone()))?;
                    match out {
                        Input::Array2(out_data) => Ok(Input::Ragged {
                            data: out_data,
                            lengths: lengths.clone(),
                        }),
                        other => Err(Error::Unsupported(format!(
                            "with_array inner produced {} rows (expected Array2)",
                            other.n_rows()
                        ))),
                    }
                }
                Input::List2(docs) => {
                    let lengths: Vec<usize> = docs.iter().map(|d| d.nrows()).collect();
                    let flat = flatten_with_pad(docs, *pad);
                    let out = inner.forward(&Input::Array2(flat))?;
                    match out {
                        Input::Array2(out_data) => Ok(Input::List2(unflatten_with_pad(
                            &out_data, &lengths, *pad,
                        )?)),
                        other => Err(Error::Unsupported(format!(
                            "with_array inner produced {} rows (expected Array2)",
                            other.n_rows()
                        ))),
                    }
                }
                Input::ListInts2(_) | Input::Ids(_) => {
                    let docs = input.as_list_ints2()?;
                    let lengths: Vec<usize> = docs.iter().map(|d| d.n_rows()).collect();
                    let flat = flatten_ints(&docs, *pad);
                    let out = inner.forward(&Input::Ints2(flat))?;
                    match out {
                        Input::Array2(out_data) => Ok(Input::List2(unflatten_with_pad(
                            &out_data, &lengths, *pad,
                        )?)),
                        other => Err(Error::Unsupported(format!(
                            "with_array inner produced {} rows (expected Array2)",
                            other.n_rows()
                        ))),
                    }
                }
                _ => inner.forward(input), // arrays pass through unchanged
            },
            Layer::ExpandWindow { window_size } => match input {
                Input::Array2(x) => Ok(Input::Array2(seq2col(x, *window_size, None))),
                Input::Ragged { data, lengths } => Ok(Input::Ragged {
                    data: seq2col(data, *window_size, Some(lengths)),
                    lengths: lengths.clone(),
                }),
                _ => Err(Error::Unsupported(
                    "expand_window expects Array2 or Ragged".into(),
                )),
            },
            Layer::Residual(inner) => match input {
                Input::Array2(x) => match inner.forward(input)? {
                    Input::Array2(y) => Ok(Input::Array2(x + y)),
                    other => Err(Error::Unsupported(format!(
                        "residual inner produced {} rows (expected Array2)",
                        other.n_rows()
                    ))),
                },
                Input::Ragged { data, lengths } => match inner.forward(input)? {
                    Input::Ragged { data: y, .. } => Ok(Input::Ragged {
                        data: data + y,
                        lengths: lengths.clone(),
                    }),
                    other => Err(Error::Unsupported(format!(
                        "residual inner produced {} rows (expected Ragged)",
                        other.n_rows()
                    ))),
                },
                Input::List2(docs) => match inner.forward(input)? {
                    Input::List2(ys) => {
                        let out = docs
                            .iter()
                            .zip(ys)
                            .map(|(x, y)| x + y)
                            .collect();
                        Ok(Input::List2(out))
                    }
                    other => Err(Error::Unsupported(format!(
                        "residual inner produced {} rows (expected List2)",
                        other.n_rows()
                    ))),
                },
                _ => Err(Error::Unsupported(
                    "residual expects Array2/Ragged/List2".into(),
                )),
            },
            Layer::ParserModel { .. } => Err(Error::Unsupported(
                "TransitionModel needs parser state machinery; use Layer::parser_parts() + \
                 PrecomputableAffine::hidden_for_states() + the upper Linear layer"
                    .into(),
            )),
        }
    }

    /// Access the TransitionModel parts for parser/ner inference:
    /// (tok2vec chain, lower PrecomputableAffine, optional upper Linear).
    pub fn parser_parts(&self) -> Option<(&Layer, &PrecomputableAffine, Option<&Layer>)> {
        match self {
            Layer::ParserModel {
                tok2vec,
                lower,
                upper,
            } => Some((tok2vec, lower, upper.as_deref())),
            _ => None,
        }
    }

    /// Deserialize a thinc model blob (the `model` file inside a spaCy
    /// component dir). The graph is rebuilt from the root node name (thinc
    /// composes names losslessly for spaCy graphs), then attrs/params are
    /// filled per BFS node position — mirroring spaCy's from_bytes fill of a
    /// config-built graph, with node count and names verified.
    pub fn from_thinc_bytes(bytes: &[u8]) -> Result<Layer> {
        blob::build_graph(&blob::decode_model_bytes(bytes)?)
    }
}

fn expect_array2<'a>(input: &'a Input, layer: &str) -> Result<&'a Array2<f32>> {
    match input {
        Input::Array2(x) => Ok(x),
        other => Err(Error::Unsupported(format!(
            "{layer} expects a dense Array2 input, got {} rows",
            other.n_rows()
        ))),
    }
}

/// thinc HashEmbed.forward: hash each id 4x (seed), mod nV, sum table rows.
fn hashembed_embed(table: &Array2<f32>, width: usize, seed: u32, ids: &[u64]) -> Result<Array2<f32>> {
    let n_v = table.nrows();
    let mut out = Array2::<f32>::zeros((ids.len(), width));
    let table_flat = table.as_slice().ok_or_else(|| Error::BadModel("embedding table not contiguous".into()))?;
    for (i, id) in ids.iter().enumerate() {
        let keys = crate::hash::thinc_hash4(*id, seed);
        let mut row = out.row_mut(i);
        for k in keys {
            let idx = (k % n_v as u32) as usize;
            if idx >= n_v {
                return Err(Error::Unsupported(format!(
                    "embedding index {idx} out of range (nV={n_v})"
                )));
            }
            let base = idx * width;
            for c in 0..width {
                row[c] += table_flat[base + c];
            }
        }
    }
    Ok(out)
}

/// Flatten per-doc int matrices with pad rows (`ops.flatten` on Ints2d).
fn flatten_ints(docs: &[Ints2], pad: usize) -> Ints2 {
    let nonempty: Vec<&Ints2> = docs.iter().filter(|d| !d.data.is_empty()).collect();
    let n_cols = nonempty.first().map_or(0, |d| d.n_cols);
    let total: usize = nonempty.iter().map(|d| d.n_rows()).sum::<usize>()
        + pad * (nonempty.len() + 1);
    let mut data = vec![0u64; total * n_cols];
    let mut row = pad;
    for d in &nonempty {
        for (i, v) in d.data.iter().enumerate() {
            data[row * n_cols + i] = *v;
        }
        row += d.n_rows() + pad;
    }
    Ints2 { data, n_cols }
}

/// Unflatten int matrices with pad rows (`ops.unflatten` on Ints2d).
fn unflatten_ints(x: &Ints2, lengths: &[usize], pad: usize) -> Result<Vec<Ints2>> {
    let padded: Vec<usize> = lengths
        .iter()
        .map(|l| if pad > 0 && *l > 0 { l + pad } else { *l })
        .collect();
    let sum: usize = padded.iter().sum::<usize>() + pad;
    if sum != x.n_rows() {
        return Err(Error::ShapeMismatch {
            expected: vec![sum, x.n_cols],
            got: vec![x.n_rows(), x.n_cols],
        });
    }
    let mut out = Vec::with_capacity(lengths.len());
    let mut start = 0usize;
    for l in &padded {
        let rows = x.data[start * x.n_cols..(start + l) * x.n_cols].to_vec();
        out.push(if pad > 0 && rows.len() >= pad * x.n_cols {
            Ints2 {
                data: rows[pad * x.n_cols..].to_vec(),
                n_cols: x.n_cols,
            }
        } else {
            Ints2 {
                data: rows,
                n_cols: x.n_cols,
            }
        });
        start += l;
    }
    Ok(out)
}
