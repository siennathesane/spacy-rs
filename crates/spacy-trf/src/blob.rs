//! Parser for the `transformer/model` blob shipped in spaCy trf model wheels
//! (en_core_web_trf 3.8.0 et al.).
//!
//! Layout (verified against en_core_web_trf-3.8.0 and uk_core_news_trf /
//! fr_dep_news_trf 3.8.0, spacy-curated-transformers 0.3.1, thinc 10.x): the
//! file is one msgpack map
//! `{"nodes": [...], "attrs": [...], "params": [...], "shims": [...]}`
//! describing the thinc model graph. Byte-BPE wheels (en_core_web_trf):
//!
//! ```text
//! node 0: transformer_model (refs: piece_encoder -> 3, transformer -> 6)
//! node 1: with_non_ws_tokens
//! node 2: byte_bpe_encoder>>with_strided_spans>>remove_bos_eos
//! node 3: byte_bpe_encoder          attrs: byte_bpe_processor (msgpack bytes),
//!                                        unk/bos/eos_piece (msgpack str)
//! node 4: with_strided_spans        attrs: stride/window/batch_size (msgpack ints)
//! node 5: remove_bos_eos
//! node 6: pytorch (PyTorchWrapper)  shims: [msgpack bytes {"config","state"}]
//! ```
//!
//! SentencePiece wheels (XLM-R: uk/ru/xx/da core trf et al., CamemBERT:
//! fr_dep_news_trf + sl_core_news_trf — same positions, different chain;
//! the raw ModelProto may be trainer_spec UNIGRAM (uk/fr) or BPE
//! (da/sl) — `SentencePiece::from_protobuf` auto-detects on model_type):
//!
//! ```text
//! node 2: sentencepiece_encoder>>xlmr_adapter>>with_strided_spans>>remove_bos_eos
//! node 3: sentencepiece_encoder>>xlmr_adapter
//! node 6: sentencepiece_encoder     attrs: sentencepiece_processor (RAW
//!                                        SentencePiece ModelProto bytes)
//! node 7: xlmr_adapter | camembert_adapter
//! ```
//!
//! WordPiece wheels (BERT: zh_core_web_trf = bert-base-chinese,
//! de_dep_news_trf = bert-base-german-cased; ca/it/pt/es trf ship the same
//! layout — chain WITHOUT an adapter node):
//!
//! ```text
//! node 2: wordpiece_encoder>>with_strided_spans>>remove_bos_eos
//! node 3: wordpiece_encoder         attrs: wordpiece_processor (newline-
//!                                        joined utf8 vocab list, id = line
//!                                        index), unk/bos/eos_piece (msgpack
//!                                        str), lowercase, strip_accents
//!                                        (msgpack bools)
//! node 6: pytorch (BERT state dict: embeddings.<name> — no `inner.`)
//! ```
//!
//! The piece-encoder node name is the selection key: `byte_bpe_encoder` →
//! [`PieceEncoder::ByteBpe`] with `unk/bos/eos_piece` attrs; `sentencepiece_encoder` →
//! [`PieceEncoder::SentencePiece`] whose special ids come from the proto's
//! `trainer_spec` (uk/fr wheels: unk 0 / bos 1 / eos 2 / pad -1); and
//! `wordpiece_encoder` → [`PieceEncoder::WordPiece`] with the vocab payload
//! plus `unk/bos/eos_piece` names (ids resolve via the initial-piece
//! lookup, e.g. zh [CLS]=101/[SEP]=102/[UNK]=100, de 3/4/2) and the
//! `lowercase`/`strip_accents` flags. The chained adapter
//! (`xlmr_adapter` → fairseq offset +1 with unk→3, bos→0, eos→2;
//! `camembert_adapter` → offset +4 with unk→3) is recorded in
//! [`TrfBlob::adapter`] — wordpiece wheels ship no adapter (identity).
//!
//! `state` is a `torch.save` zip (see `torchzip`), `byte_bpe_processor` is
//! msgpack `{"vocab": {piece -> id}, "merges": [[left, right], ...]}`.

use std::collections::HashMap;

use spacy_nn::msgpack;

use crate::pipeline::{PieceAdapter, PieceEncoder};
use crate::{bbpe::ByteBpe, sp::SentencePiece, wp::WordPiece, Error, Result};

/// Everything the Rust pipeline needs from the wheel's transformer component.
pub struct TrfBlob {
    /// Piece encoder parsed from the wheel (`byte_bpe_encoder`,
    /// `sentencepiece_encoder` or `wordpiece_encoder` node).
    pub piece_encoder: PieceEncoder,
    /// Piece-id post-processor chained after the encoder
    /// (`xlmr_adapter` / `camembert_adapter`; identity for byte-BPE and
    /// wordpiece wheels).
    pub adapter: PieceAdapter,
    /// Special piece names (byte-BPE + wordpiece node attrs; empty for
    /// sentencepiece where ids live in the proto's trainer_spec).
    pub unk_piece: String,
    pub bos_piece: String,
    pub eos_piece: String,
    /// `with_strided_spans` attrs (node 4).
    pub stride: usize,
    pub window: usize,
    pub batch_size: usize,
    /// Output width from the root node's `nO` dim (768 for RoBERTa-base).
    pub width: usize,
    /// The PyTorchWrapper shim's `torch.save` state dict (f32 tensors).
    pub weights: Vec<crate::torchzip::TorchTensor>,
}

/// Decode a msgpack value as a string (srsly encodes Python str as msgpack
/// str or bin depending on context).
fn as_str(v: &msgpack::Value) -> Result<String> {
    match v {
        msgpack::Value::Str(s) => Ok(s.clone()),
        msgpack::Value::Bin(b) => Ok(String::from_utf8_lossy(b).into_owned()),
        other => Err(Error::Msgpack(format!("expected string, got {other:?}"))),
    }
}

fn as_usize(v: &msgpack::Value) -> Result<usize> {
    v.as_i64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or_else(|| Error::Msgpack(format!("expected int, got {v:?}")))
}

fn parse_blob_top(bytes: &[u8]) -> Result<msgpack::Value> {
    decode_mp(bytes)
}

/// spacy-nn's msgpack decoder returns spacy_nn::Error; flatten into ours.
fn decode_mp(bytes: &[u8]) -> Result<msgpack::Value> {
    let (v, _) = msgpack::decode(bytes).map_err(|e| Error::Msgpack(e.to_string()))?;
    Ok(v)
}

/// Parse the component blob into [`TrfBlob`].
pub fn parse_trf_blob(bytes: &[u8]) -> Result<TrfBlob> {
    let root = parse_blob_top(bytes)?;
    let map = root
        .as_map()
        .ok_or_else(|| Error::Msgpack("blob root is not a map".into()))?;

    let get = |key: &str| -> Result<&msgpack::Value> {
        map.iter()
            .find(|(k, _)| as_str(k).ok().as_deref() == Some(key))
            .map(|(_, v)| v)
            .ok_or_else(|| Error::Msgpack(format!("blob missing key {key}")))
    };

    let nodes = get("nodes")?
        .as_array()
        .ok_or_else(|| Error::Msgpack("nodes is not an array".into()))?;
    let attrs = get("attrs")?
        .as_array()
        .ok_or_else(|| Error::Msgpack("attrs is not an array".into()))?;
    let shims = get("shims")?
        .as_array()
        .ok_or_else(|| Error::Msgpack("shims is not an array".into()))?;

    if nodes.len() != attrs.len() || nodes.len() != shims.len() {
        return Err(Error::Msgpack(format!(
            "blob nodes/attrs/shims length mismatch: {}/{}/{}",
            nodes.len(),
            attrs.len(),
            shims.len()
        )));
    }

    let node_name = |node: &msgpack::Value| -> Result<String> {
        node.as_map()
            .and_then(|m| m.iter().find(|(k, _)| as_str(k).ok().as_deref() == Some("name")))
            .map(|(_, v)| as_str(v))
            .transpose()?
            .ok_or_else(|| Error::Msgpack("node without name".into()))
    };

    // root nO dim
    let mut width = 0usize;
    if let Some(node0) = nodes.first() {
        if let Some(m) = node0.as_map() {
            if let Some((_, dims)) = m.iter().find(|(k, _)| as_str(k).ok().as_deref() == Some("dims")) {
                if let Some(dm) = dims.as_map() {
                    for (k, v) in dm {
                        if as_str(k)?.as_str() == "nO" {
                            width = as_usize(v)?;
                        }
                    }
                }
            }
        }
    }
    if width == 0 {
        return Err(Error::Msgpack("root node has no nO dim".into()));
    }

    // piece-encoder node attrs + adapter chain
    let mut bbpe: Option<ByteBpe> = None;
    let mut spp: Option<SentencePiece> = None;
    let mut wpp: Option<WordPiece> = None;
    let mut adapter = PieceAdapter::Identity;
    let mut unk_piece = String::new();
    let mut bos_piece = String::new();
    let mut eos_piece = String::new();
    let mut stride = 0usize;
    let mut window = 0usize;
    let mut batch_size = 0usize;
    let mut weights: Option<Vec<crate::torchzip::TorchTensor>> = None;

    for (i, node) in nodes.iter().enumerate() {
        let name = node_name(node)?;
        let node_attrs = attrs[i]
            .as_map()
            .ok_or_else(|| Error::Msgpack(format!("attrs[{i}] is not a map")))?;
        let attr = |key: &str| -> Option<&msgpack::Value> {
            node_attrs
                .iter()
                .find(|(k, _)| as_str(k).ok().as_deref() == Some(key))
                .map(|(_, v)| v)
        };
        match name.as_str() {
            "byte_bpe_encoder" => {
                let processor_bytes = attr("byte_bpe_processor")
                    .and_then(|v| v.as_bytes())
                    .ok_or_else(|| Error::Msgpack("byte_bpe_processor attr missing".into()))?;
                bbpe = Some(parse_byte_bpe_processor(processor_bytes)?);
                let attr_string = |key: &str| -> Result<String> {
                    let v = attr(key)
                        .and_then(|v| v.as_bytes())
                        .ok_or_else(|| Error::Msgpack(format!("{key} attr missing")))?;
                    let val = decode_mp(v)?;
                    as_str(&val)
                };
                unk_piece = attr_string("unk_piece")?;
                bos_piece = attr_string("bos_piece")?;
                eos_piece = attr_string("eos_piece")?;
            }
            "sentencepiece_encoder" => {
                // thinc `serialize_attr` stored `to_protobuf()` raw bytes.
                let proto = attr("sentencepiece_processor")
                    .and_then(|v| v.as_bytes())
                    .ok_or_else(|| Error::Msgpack("sentencepiece_processor attr missing".into()))?;
                spp = Some(SentencePiece::from_protobuf(proto)?);
            }
            "wordpiece_encoder" => {
                // thinc `serialize_attr` stored the newline-joined vocab
                // list (`"\n".join(processor.to_list())`) as raw utf8.
                let vocab_bytes = attr("wordpiece_processor")
                    .and_then(|v| v.as_bytes())
                    .ok_or_else(|| Error::Msgpack("wordpiece_processor attr missing".into()))?;
                let vocab_text = String::from_utf8(vocab_bytes.to_vec())
                    .map_err(|e| Error::Msgpack(format!("vocab payload not utf8: {e}")))?;
                let vocab: Vec<String> = vocab_text.split('\n').map(str::to_string).collect();
                let attr_string = |key: &str| -> Result<String> {
                    let v = attr(key)
                        .and_then(|v| v.as_bytes())
                        .ok_or_else(|| Error::Msgpack(format!("{key} attr missing")))?;
                    let val = decode_mp(v)?;
                    as_str(&val)
                };
                unk_piece = attr_string("unk_piece")?;
                bos_piece = attr_string("bos_piece")?;
                eos_piece = attr_string("eos_piece")?;
                let attr_bool = |key: &str, default: bool| -> Result<bool> {
                    match attr(key).and_then(|v| v.as_bytes()) {
                        Some(b) => match decode_mp(b)?.as_bool() {
                            Some(v) => Ok(v),
                            None => Err(Error::Msgpack(format!("{key} attr is not a bool"))),
                        },
                        // build_bert_wordpiece_encoder_v1 defaults.
                        None => Ok(default),
                    }
                };
                let lowercase = attr_bool("lowercase", false)?;
                let strip_accents = attr_bool("strip_accents", false)?;
                wpp = Some(WordPiece::from_vocab(vocab, lowercase, strip_accents)?);
            }
            "xlmr_adapter" => adapter = PieceAdapter::Xlmr,
            "camembert_adapter" => adapter = PieceAdapter::Camembert,
            "with_strided_spans" => {
                // attrs are msgpack-encoded ints in a bytes payload
                let decode_int = |v: &msgpack::Value| -> Result<usize> {
                    let b = v
                        .as_bytes()
                        .ok_or_else(|| Error::Msgpack("stride attr is not bytes".into()))?;
                    let val = decode_mp(b)?;
                    as_usize(&val)
                };
                stride = decode_int(attr("stride").ok_or_else(|| Error::Msgpack("stride attr missing".into()))?)?;
                window = decode_int(attr("window").ok_or_else(|| Error::Msgpack("window attr missing".into()))?)?;
                batch_size = decode_int(
                    attr("batch_size")
                        .ok_or_else(|| Error::Msgpack("batch_size attr missing".into()))?,
                )?;
            }
            "pytorch" => {
                let shim_list = shims[i]
                    .as_array()
                    .ok_or_else(|| Error::Msgpack("shims entry is not a list".into()))?;
                let shim_bytes = shim_list
                    .first()
                    .and_then(|v| v.as_bytes())
                    .ok_or_else(|| Error::Msgpack("pytorch node has no shim payload".into()))?;
                let shim = decode_mp(shim_bytes)?;
                let shim_map = shim
                    .as_map()
                    .ok_or_else(|| Error::Msgpack("shim payload is not a map".into()))?;
                let state = shim_map
                    .iter()
                    .find(|(k, _)| as_str(k).ok().as_deref() == Some("state"))
                    .map(|(_, v)| v)
                    .and_then(|v| v.as_bytes())
                    .ok_or_else(|| Error::Msgpack("shim has no state".into()))?;
                weights = Some(crate::torchzip::load_state_dict(state)?);
            }
            _ => {}
        }
    }

    let piece_encoder = match (bbpe, spp, wpp) {
        (Some(b), None, None) => PieceEncoder::ByteBpe(b),
        (None, Some(s), None) => PieceEncoder::SentencePiece(s),
        (None, None, Some(w)) => PieceEncoder::WordPiece(w),
        _ => {
            return Err(Error::Msgpack(
                "blob must have exactly one byte_bpe_encoder / sentencepiece_encoder \
                 / wordpiece_encoder node"
                    .into(),
            ))
        }
    };

    Ok(TrfBlob {
        piece_encoder,
        adapter,
        unk_piece,
        bos_piece,
        eos_piece,
        stride: if stride == 0 {
            return Err(Error::Msgpack("with_strided_spans stride attr missing".into()));
        } else {
            stride
        },
        window,
        batch_size,
        width,
        weights: weights.ok_or_else(|| Error::Msgpack("no pytorch shim in blob".into()))?,
    })
}

fn parse_byte_bpe_processor(bytes: &[u8]) -> Result<ByteBpe> {
    let v = decode_mp(bytes)?;
    let map = v
        .as_map()
        .ok_or_else(|| Error::Msgpack("byte_bpe_processor is not a map".into()))?;
    let mut vocab = HashMap::new();
    let mut merges: Vec<(String, String)> = Vec::new();
    for (k, val) in map {
        match as_str(k)?.as_str() {
            "vocab" => {
                let vm = val
                    .as_map()
                    .ok_or_else(|| Error::Msgpack("vocab is not a map".into()))?;
                for (piece, id) in vm {
                    vocab.insert(as_str(piece)?, as_usize(id)? as i64);
                }
            }
            "merges" => {
                let list = val
                    .as_array()
                    .ok_or_else(|| Error::Msgpack("merges is not an array".into()))?;
                for pair in list {
                    let pm = pair
                        .as_array()
                        .filter(|p| p.len() == 2)
                        .ok_or_else(|| Error::Msgpack("merge is not a 2-tuple".into()))?;
                    merges.push((as_str(&pm[0])?, as_str(&pm[1])?));
                }
            }
            _ => {}
        }
    }
    Ok(ByteBpe::new(vocab, merges))
}
