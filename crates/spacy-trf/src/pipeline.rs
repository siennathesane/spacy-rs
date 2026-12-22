//! `TransformerPipe`: the Rust equivalent of spaCy's `curated_transformer`
//! pipe forward path (`spacy_curated_transformers` 0.3.1), producing the
//! per-token vectors downstream components consume.
//!
//! Exact data flow (per `build_transformer_model_v1`):
//! `piece_encoder` -> `with_strided_spans(window, stride, batch_size)` ->
//! torch encoder -> overlap averaging -> `_strided_arrays_to_ragged` ->
//! `remove_bos_eos` -> (listener) thinc `reduce_mean` pooling.
//!
//! Piece/token alignment contract (all three piece-encoder families): one
//! ragged length entry per spaCy token; whitespace tokens contribute 0
//! pieces; BOS/EOS are single entries at the ends.
//!
//! Handoff to the pipeline (documented for the integration pass): the same
//! `token_vectors` that `LastTransformerLayerListener.v1` +
//! `with_ragged_last_layer(reduce_mean)` produce — shape `(n_tokens, width)`,
//! zero rows for whitespace tokens — feed the tagger/parser/ner tok2vec
//! listeners exactly like sm/md/lg tok2vec outputs.

use burn::tensor::backend::Backend;
use ndarray::Array2;

use crate::bbpe::{encode_doc, ByteBpe};
use crate::model::RobertaEncoder;
use crate::sp::SentencePiece;
use crate::wp::WordPiece;
use crate::{Error, Result};

/// The doc-level piece encoder, pluggable over the three thinc piece
/// encoders shipped in trf wheels.
///
/// Selection key (see `blob.rs`): the blob's piece-encoder node name —
/// `byte_bpe_encoder` (en_core_web_trf, GPT-2 byte-BPE),
/// `sentencepiece_encoder` (XLM-R / CamemBERT wheels: uk/fr/ru/xx trf
/// unigram + da/sl trf BPE et al.) or `wordpiece_encoder` (BERT wheels: zh_core_web_trf /
/// de_dep_news_trf / ca/it/pt/es trf, chained as
/// `wordpiece_encoder>>with_strided_spans>>remove_bos_eos` — wordpiece
/// wheels ship NO id adapter, the vocab ids are already final).
///
/// Doc-encoding contract differences: byte-BPE encodes
/// `prev_token.whitespace_ + token.text` (GPT-2 keeps the preceding space);
/// SentencePiece and WordPiece encode `token.text` ALONE (SP models own the
/// whitespace via `▁`; BERT's basic tokenizer never sees spaCy-internal
/// whitespace because `with_non_ws_tokens` drops whitespace tokens). The
/// WordPiece path additionally pre-splits each token on punctuation
/// (`wp::bert_preprocess`) and honors the serialized `lowercase` /
/// `strip_accents` attrs. All families emit `[BOS] + per-token pieces +
/// [EOS]` with one ragged length per token, 0 entries for whitespace tokens.
pub enum PieceEncoder {
    ByteBpe(ByteBpe),
    SentencePiece(SentencePiece),
    WordPiece(WordPiece),
}

impl From<ByteBpe> for PieceEncoder {
    fn from(b: ByteBpe) -> Self {
        PieceEncoder::ByteBpe(b)
    }
}

impl From<SentencePiece> for PieceEncoder {
    fn from(s: SentencePiece) -> Self {
        PieceEncoder::SentencePiece(s)
    }
}

impl From<WordPiece> for PieceEncoder {
    fn from(w: WordPiece) -> Self {
        PieceEncoder::WordPiece(w)
    }
}

/// Piece-id post-processor (`tokenization/sentencepiece_adapters.py`),
/// applied to the full id sequence INCLUDING the bos/eos entries.
///
/// - `Xlmr` (`xlmr_adapter`, XLM-RoBERTa wheels): fairseq realignment
///   unk 0 -> 3, bos 1 -> 0, eos 2 -> 2, else +1.
/// - `Camembert` (`camembert_adapter`, fr_dep_news_trf): unk 0 -> 3,
///   else +4 (spp bos 1 -> 5, eos 2 -> 6).
/// - `Identity`: byte-BPE wheels and wordpiece/BERT wheels (the BERT vocab
///   ids are already final; no adapter node in those blobs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PieceAdapter {
    #[default]
    Identity,
    Xlmr,
    Camembert,
}

impl PieceAdapter {
    pub fn map(&self, id: i64) -> i64 {
        const SPP_UNK: i64 = 0;
        const SPP_BOS: i64 = 1;
        const SPP_EOS: i64 = 2;
        const FAIRSEQ_BOS: i64 = 0;
        const FAIRSEQ_EOS: i64 = 2;
        const FAIRSEQ_UNK: i64 = 3;
        match self {
            PieceAdapter::Identity => id,
            PieceAdapter::Xlmr => {
                if id == SPP_UNK {
                    FAIRSEQ_UNK
                } else if id == SPP_BOS {
                    FAIRSEQ_BOS
                } else if id == SPP_EOS {
                    FAIRSEQ_EOS
                } else {
                    id + 1
                }
            }
            PieceAdapter::Camembert => {
                if id == SPP_UNK {
                    FAIRSEQ_UNK
                } else {
                    id + 4
                }
            }
        }
    }
}

/// One spaCy token for piece encoding. `prev_trailing_ws` is the trailing
/// whitespace string of the PREVIOUS token (spaCy `doc[i-1].whitespace_`,
/// i.e. `" "` or `""`); pass `""` for token 0. (Only consumed by the
/// byte-BPE encoder; SentencePiece ignores it.)
#[derive(Debug, Clone, Copy)]
pub struct TokenInput<'a> {
    pub text: &'a str,
    pub is_space: bool,
    pub prev_trailing_ws: &'a str,
}

impl<'a> TokenInput<'a> {
    pub fn new(text: &'a str, is_space: bool, prev_trailing_ws: &'a str) -> Self {
        TokenInput {
            text,
            is_space,
            prev_trailing_ws,
        }
    }
}

/// Per-document transformer output — the `doc._.trf_data` equivalent
/// (`DocTransformerOutput.last_hidden_layer_state` ragged + pooled vectors).
#[derive(Debug, Clone)]
pub struct DocTrfOutput {
    /// Piece ids INCLUDING bos/eos, as fed to the encoder (debug/serialization).
    pub piece_ids: Vec<i64>,
    /// Per-token piece counts INCLUDING the two bos/eos entries (i.e. the
    /// `byte_bpe_encoder` lengths). `token_lengths` below is post-strip.
    pub lengths_with_markers: Vec<i64>,
    /// Per-token piece counts after BOS/EOS strip (what `doc._.trf_data`
    /// ragged lengths hold). Zero-length entries = whitespace tokens.
    pub token_lengths: Vec<i64>,
    /// Last hidden states per piece AFTER BOS/EOS strip,
    /// `(n_pieces, width)` row-major (`last_hidden_layer_state.dataXd`).
    pub last_hidden: Array2<f32>,
    /// Mean-pooled per-token vectors `(n_tokens, width)`
    /// (`with_ragged_last_layer(reduce_mean)` output); whitespace tokens
    /// get zero rows (thinc reduce_mean semantics for length-0 groups).
    pub token_vectors: Array2<f32>,
    pub width: usize,
}

/// The transformer pipe (burn-backed). The backend defaults to
/// [`crate::model::DefaultBackend`] — `Autodetect<Wgpu>` (Metal on macOS)
/// with the `wgpu` feature, CPU ndarray otherwise; ndarray builds can pin
/// `TransformerPipe<NdArrayB>` explicitly.
pub struct TransformerPipe<B: Backend = crate::model::DefaultBackend> {
    encoder: RobertaEncoder<B>,
    piece_encoder: PieceEncoder,
    adapter: PieceAdapter,
    bos_id: i64,
    eos_id: i64,
    unk_id: i64,
    stride: usize,
    window: usize,
    batch_size: usize,
}

impl<B: Backend> TransformerPipe<B> {
    /// Build from explicit parts (other trf models with different encoders).
    /// Accepts any piece encoder (`ByteBpe`, `SentencePiece`, `WordPiece`,
    /// or an already-wrapped [`PieceEncoder`]); the adapter defaults to
    /// [`PieceAdapter::Identity`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts<B2: Backend>(
        encoder: RobertaEncoder<B2>,
        piece_encoder: impl Into<PieceEncoder>,
        bos_id: i64,
        eos_id: i64,
        unk_id: i64,
        stride: usize,
        window: usize,
        batch_size: usize,
    ) -> TransformerPipe<B2> {
        Self::from_parts_with_adapter(
            encoder,
            piece_encoder.into(),
            PieceAdapter::Identity,
            bos_id,
            eos_id,
            unk_id,
            stride,
            window,
            batch_size,
        )
    }

    /// `from_parts` with an explicit piece adapter (SentencePiece wheels:
    /// `Xlmr` or `Camembert`; the bos/eos/unk ids are pre-adapter, i.e. the
    /// raw spp trainer_spec ids).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_adapter<B2: Backend>(
        encoder: RobertaEncoder<B2>,
        piece_encoder: PieceEncoder,
        adapter: PieceAdapter,
        bos_id: i64,
        eos_id: i64,
        unk_id: i64,
        stride: usize,
        window: usize,
        batch_size: usize,
    ) -> TransformerPipe<B2> {
        TransformerPipe {
            encoder,
            piece_encoder,
            adapter,
            bos_id,
            eos_id,
            unk_id,
            stride,
            window,
            batch_size,
        }
    }

    pub fn encoder(&self) -> &RobertaEncoder<B> {
        &self.encoder
    }

    pub fn piece_encoder(&self) -> &PieceEncoder {
        &self.piece_encoder
    }

    pub fn adapter(&self) -> PieceAdapter {
        self.adapter
    }

    pub fn width(&self) -> usize {
        self.encoder.config().hidden_width
    }

    /// Piece-encoder forward (`byte_bpe_encoder_forward` /
    /// `sentencepiece_encoder_forward` / `wordpiece_encoder_forward` +
    /// adapter): `[BOS] per-token pieces [EOS]` with one length entry per
    /// token (0 for whitespace tokens), adapter applied to the id sequence.
    pub fn encode_pieces(&self, tokens: &[TokenInput]) -> (Vec<i64>, Vec<i64>) {
        let (mut ids, lens) = match &self.piece_encoder {
            PieceEncoder::ByteBpe(bbpe) => {
                let refs: Vec<(&str, bool)> =
                    tokens.iter().map(|t| (t.text, t.is_space)).collect();
                let ws: Vec<&str> = tokens.iter().map(|t| t.prev_trailing_ws).collect();
                encode_doc(bbpe, self.bos_id, self.eos_id, self.unk_id, &refs, &ws)
                    .expect("encode_doc lengths checked above")
            }
            PieceEncoder::SentencePiece(spp) => {
                // sentencepiece_encoder_forward: token.text ALONE (SP owns
                // whitespace via the ▁ escape); bos/eos from trainer_spec.
                let mut ids = vec![spp.bos_id()];
                let mut lens = vec![1i64];
                for token in tokens {
                    let pieces = if token.is_space {
                        Vec::new()
                    } else {
                        spp.encode_as_ids(token.text)
                    };
                    lens.push(pieces.len() as i64);
                    ids.extend(pieces);
                }
                ids.push(spp.eos_id());
                lens.push(1);
                (ids, lens)
            }
            PieceEncoder::WordPiece(wpp) => {
                // wordpiece_encoder_forward: token.text ALONE (or lower_),
                // pre-split on punctuation; -1 sentinel remapped to unk;
                // bos/eos are the [CLS]/[SEP] ids.
                let mut ids = vec![self.bos_id];
                let mut lens = vec![1i64];
                for token in tokens {
                    let pieces = if token.is_space {
                        Vec::new()
                    } else {
                        wpp.encode_token(token.text, self.unk_id)
                    };
                    lens.push(pieces.len() as i64);
                    ids.extend(pieces);
                }
                ids.push(self.eos_id);
                lens.push(1);
                (ids, lens)
            }
        };
        if self.adapter != PieceAdapter::Identity {
            for id in &mut ids {
                *id = self.adapter.map(*id);
            }
        }
        (ids, lens)
    }

    /// Full forward: pieces -> strided windows -> encoder -> overlap average
    /// -> ragged reassembly -> BOS/EOS strip -> mean pooling. Mirrors
    /// `with_strided_spans_forward` + `remove_bos_eos` + the listener's
    /// `reduce_mean`.
    pub fn process(&self, tokens: &[TokenInput]) -> Result<DocTrfOutput> {
        let width = self.width();
        let (piece_ids, lengths) = self.encode_pieces(tokens);
        let n_pieces = piece_ids.len();

        // ---- strided windows over the piece sequence (single doc) ----
        let windows = strided_windows(&piece_ids, self.window, self.stride);

        // ---- encoder forward in batches of `batch_size` windows ----
        // Padded with `padding_idx`; the encoder derives the mask/positions
        // from it exactly like `AttentionMask(x.ne(padding_idx))`.
        let pad = self.encoder.config().padding_idx;
        let mut window_outputs: Vec<Vec<f32>> = Vec::with_capacity(windows.len());
        let mut start = 0usize;
        while start < windows.len() {
            let end = (start + self.batch_size).min(windows.len());
            let batch = &windows[start..end];
            let max_len = batch.iter().map(|w| w.len()).max().unwrap_or(0);
            let n = batch.len();
            let mut ids = vec![pad; n * max_len];
            for (i, w) in batch.iter().enumerate() {
                ids[i * max_len..i * max_len + w.len()].copy_from_slice(w);
            }
            let device = self.encoder.device().clone();
            let ids_tensor = burn::tensor::Tensor::<
                B,
                2,
                burn::tensor::Int,
            >::from_data(burn::tensor::TensorData::new(ids, [n, max_len]), &device);
            let out = self.encoder.forward(&ids_tensor); // (n, max_len, width)
            let data = out.to_data();
            let vals: Vec<f32> = data
                .to_vec::<f32>()
                .map_err(|e| Error::Unsupported(format!("encoder output f32: {e:?}")))?;
            for (i, w) in batch.iter().enumerate() {
                let base = i * max_len * width;
                window_outputs.push(vals[base..base + w.len() * width].to_vec());
            }
            start = end;
        }

        // ---- overlap averaging (`_apply_to_overlaps` + `_average_arrays`) ----
        // Writes into the previous window's tail are irrelevant for the
        // final result (reassembly only reads the first `stride` rows of
        // each window), so the previous tail is kept as an owned copy.
        let mut doc_len = n_pieces;
        let mut prev_tail: Option<(Vec<f32>, usize)> = None; // rows x width
        let overlap_base = self.window - self.stride;
        for w in &mut window_outputs {
            let w_rows = w.len() / width;
            let overlap = overlap_base.min(doc_len);
            if let Some((pt, _prows)) = &mut prev_tail {
                let prev_rows = pt.len() / width;
                let use_rows = overlap.min(prev_rows);
                let tstart = prev_rows - use_rows;
                for j in 0..use_rows {
                    for c in 0..width {
                        let m = 0.5 * (pt[(tstart + j) * width + c] + w[j * width + c]);
                        pt[(tstart + j) * width + c] = m;
                        w[j * width + c] = m;
                    }
                }
            }
            let tail_rows = overlap.min(w_rows);
            let tstart = w_rows.saturating_sub(overlap);
            prev_tail = Some((w[tstart * width..].to_vec(), tail_rows));
            doc_len -= self.stride.min(doc_len);
        }

        // ---- ragged reassembly (`_strided_arrays_to_ragged`) ----
        // Take the first min(stride, remaining) rows of each window.
        let mut rows: Vec<f32> = Vec::with_capacity(n_pieces * width);
        let mut remaining = n_pieces;
        for w in &window_outputs {
            let take = self.stride.min(remaining);
            rows.extend_from_slice(&w[..take * width]);
            remaining -= take;
        }
        debug_assert_eq!(remaining, 0);
        debug_assert_eq!(rows.len(), n_pieces * width);

        // ---- remove_bos_eos (thinc Ragged[1:-1]) ----
        // rows: drop first + last; lengths: drop first + last entries.
        if lengths.len() < 2 {
            return Err(Error::BadModel(
                "piece sequence shorter than bos/eos pair".into(),
            ));
        }
        let token_lengths: Vec<i64> = lengths[1..lengths.len() - 1].to_vec();
        let inner_rows = n_pieces - 2;
        let mut last_hidden = Array2::<f32>::zeros((inner_rows.max(0), width));
        for r in 0..inner_rows {
            let src = (r + 1) * width;
            last_hidden
                .row_mut(r)
                .assign(&ndarray::ArrayView1::from(&rows[src..src + width]));
        }

        // ---- reduce_mean pooling (zero rows for 0-length groups) ----
        let n_tokens = token_lengths.len();
        let mut token_vectors = Array2::<f32>::zeros((n_tokens, width));
        {
            let mut start_row = 0usize;
            for (t, &len) in token_lengths.iter().enumerate() {
                let len = len as usize;
                if len > 0 {
                    let mut sum = vec![0f32; width];
                    for p in 0..len {
                        let row = start_row + p;
                        if row >= inner_rows {
                            return Err(Error::BadInput(format!(
                                "token {t} pieces exceed stripped rows ({row} >= {inner_rows})"
                            )));
                        }
                        for c in 0..width {
                            sum[c] += last_hidden[[row, c]];
                        }
                    }
                    for c in 0..width {
                        token_vectors[[t, c]] = sum[c] / len as f32;
                    }
                }
                start_row += len;
            }
            if start_row != inner_rows {
                return Err(Error::BadInput(format!(
                    "token lengths sum {start_row} != stripped piece rows {inner_rows}"
                )));
            }
        }

        Ok(DocTrfOutput {
            piece_ids,
            lengths_with_markers: lengths,
            token_lengths,
            last_hidden,
            token_vectors,
            width,
        })
    }
}

/// `from_blob` builds on the default backend: `Autodetect<Wgpu>` with the
/// `wgpu` feature (the auto-selected adapter — Metal on macOS), CPU ndarray
/// otherwise. Pinned to the concrete type so call sites resolve without
/// backend annotations.
impl TransformerPipe<crate::model::DefaultBackend> {
    /// Build from a parsed wheel blob (`blob::parse_trf_blob`) + encoder
    /// config (from `[components.transformer.model]`; use
    /// `RobertaConfig::roberta_base()` for en_core_web_trf 3.8.0,
    /// `RobertaConfig::xlmr_base()` for the XLM-R wheels,
    /// `RobertaConfig::xlmr_for_da()` for da_core_news_trf 3.8.0,
    /// `RobertaConfig::camembert_for_sl()` for sl_core_news_trf 3.8.0,
    /// `RobertaConfig::bert_base_chinese()` for zh_core_web_trf 3.8.0 and
    /// `RobertaConfig::bert_base_german_cased()` for de_dep_news_trf 3.8.0).
    pub fn from_blob(
        blob: crate::blob::TrfBlob,
        cfg: crate::model::RobertaConfig,
    ) -> Result<Self> {
        let device = crate::model::default_device();
        let encoder = RobertaEncoder::from_state_dict(cfg, blob.weights, &device)?;
        let (bos_id, eos_id, unk_id) = match &blob.piece_encoder {
            PieceEncoder::ByteBpe(b) => {
                let resolve = |piece: &str, what: &str| -> Result<i64> {
                    b.piece_id(piece)
                        .ok_or_else(|| Error::BadModel(format!("{what} piece '{piece}' not in vocab")))
                };
                (
                    resolve(&blob.bos_piece, "bos")?,
                    resolve(&blob.eos_piece, "eos")?,
                    resolve(&blob.unk_piece, "unk")?,
                )
            }
            // SentencePiece wheels carry the special ids in the proto's
            // trainer_spec (uk/fr 3.8.0: unk 0, bos 1, eos 2, pad -1).
            PieceEncoder::SentencePiece(s) => (s.bos_id(), s.eos_id(), s.unk_id()),
            // WordPiece wheels carry the piece names ([CLS]/[SEP]/[UNK]);
            // ids resolve via the initial-piece lookup (zh: 101/102/100,
            // de: 3/4/2).
            PieceEncoder::WordPiece(w) => (
                w.get_initial(&blob.bos_piece)?,
                w.get_initial(&blob.eos_piece)?,
                w.get_initial(&blob.unk_piece)?,
            ),
        };
        Ok(TransformerPipe {
            encoder,
            piece_encoder: blob.piece_encoder,
            adapter: blob.adapter,
            bos_id,
            eos_id,
            unk_id,
            stride: blob.stride,
            window: blob.window,
            batch_size: blob.batch_size.max(1),
        })
    }
}

/// `_ragged_to_strided_arrays` for one doc: overlapping piece-id windows
/// (`window` rows each, stepping `stride`; last window may be shorter).
pub fn strided_windows(pieces: &[i64], window: usize, stride: usize) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut data = pieces;
    while !data.is_empty() {
        let take = window.min(data.len());
        out.push(data[..take].to_vec());
        data = &data[stride.min(data.len())..];
    }
    out
}
