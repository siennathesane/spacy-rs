//! Pure-Rust transformer inference for spaCy `trf` pipelines.
//!
//! Replaces the Python stack used by released spaCy trf models
//! (en_core_web_trf et al., which ship the `curated_transformer` factory of
//! spacy-curated-transformers 0.3.x on top of curated-transformers 0.1.1 +
//! PyTorch) with a burn-based implementation (wgpu/Metal with the crate's
//! `wgpu` feature, CPU ndarray without it).
//!
//! Data flow (mirrors `spacy_curated_transformers` exactly):
//! 1. per-doc piece encoding: `[BOS] piece_ids(tok_i)... [EOS]`, one ragged
//!    length entry per spaCy token (0 for whitespace tokens) — `bbpe.rs`
//!    (byte-BPE wheels, en_core_web_trf: encodes prev_ws + token.text),
//!    `sp.rs` (SentencePiece wheels — unigram: uk/fr trf; BPE merge loop:
//!    da/sl trf — encodes token.text alone, then an xlmr/camembert fairseq
//!    adapter remaps the ids) or `wp.rs`
//!    (wordpiece/BERT wheels, zh/de/ca/it/pt trf: encodes token.text alone
//!    after punctuation splitting, `[CLS]`/`[SEP]` markers, no adapter)
//! 2. strided windows over the piece sequence (`window=144, stride=104` for
//!    en_core_web_trf 3.8.0; 208/152 zh, 176/136 de) — `pipeline.rs`
//! 3. RoBERTa/BERT encoder forward (burn, f32) — `model.rs`
//! 4. average of overlapping window rows, reassembly into per-doc piece
//!    vectors, BOS/EOS row strip (`remove_bos_eos`) — `pipeline.rs`
//! 5. per-token vectors via mean pooling over each token's piece rows
//!    (thinc `reduce_mean`; zero rows for whitespace tokens) — `pipeline.rs`
//!
//! Weight loading parses the real `transformer/model` blob shipped inside
//! the spaCy model wheel: a thinc msgpack graph whose `pytorch` node shim
//! carries a `torch.save` (zip + pickle) state_dict — `blob.rs`, `torchzip.rs`.
#![allow(clippy::too_many_arguments)]

pub mod bbpe;
pub mod blob;
pub mod model;
pub mod pipeline;
pub mod sp;
pub mod torchzip;
pub mod wp;

/// Flat error type (house style: no anyhow/thiserror).
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// msgpack structural problems in the thinc blob / tokenizer attrs.
    Msgpack(String),
    /// torch.save (zip) container problems.
    TorchZip(String),
    /// pickle opcode / value problems inside the torch state dict.
    Pickle(String),
    /// Unsupported model/config feature (e.g. non-f32 storage).
    Unsupported(String),
    ShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
    BadModel(String),
    /// Doc/sequence bookkeeping failures.
    BadInput(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Msgpack(e) => write!(f, "msgpack error: {e}"),
            Error::TorchZip(e) => write!(f, "torch zip error: {e}"),
            Error::Pickle(e) => write!(f, "pickle error: {e}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            Error::BadModel(why) => write!(f, "bad model blob: {why}"),
            Error::BadInput(why) => write!(f, "bad input: {why}"),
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
